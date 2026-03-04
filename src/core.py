import commons_codebase.src.core as commons
import statsmodels.formula.api as smf
import src.folders as folders
import src.config as config
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels
import matplotlib as mpl
from scipy import stats
import pingouin as pg
import pandas as pd
import numpy as np
import itertools
import warnings
import math
import os


warnings.filterwarnings(
    "ignore",
    category=statsmodels.tools.sm_exceptions.ConvergenceWarning)


class DataWrangl():
    ''' Functions to create a long-form DataFrame containing all data '''

    @staticmethod
    def get_df_master(df_redcap, fname_lowdose, fname_highdose, **save):
        '''
        Creates a long-form master DataFrame containing all trial data, including calculated scores and protocol/condition assignments.

        Args:
            df_redcap (pd.DataFrame): REDCap export DataFrame.
            fname_lowdose (str): Filename of the low-dose blinding sheet (assumed to be in folders.data).
            fname_highdose (str): Filename of the high-dose blinding sheet (assumed to be in folders.data).
            save (dict, optional): Output options; if provided, results are saved to disk.

        Returns:
            df_master (pd.DataFrame): Long-form master DataFrame containing all trial data, including calculated scores and protocol/condition assignments.
        '''

        assert isinstance(df_redcap, pd.DataFrame)
        assert isinstance(fname_lowdose, str)
        assert isinstance(fname_highdose, str)

        df_missingitems = pd.DataFrame()
        df_master = pd.DataFrame()

        # Pre-process steps
        df_redcap = Helpers.preprocess_psychist_scores(df_redcap)
        df_redcap = Helpers.preprocess_trtguess(df_redcap)

        # GQ6 and TIPI/BIG5 questionnaires go from 1-7 according to official guide,
        # but on REDCap they go 0-6, fixing this missmatch by adding 1 to every
        # item
        df_redcap.loc[(df_redcap.gq6_complete == 2),
                      [f'gq6_{idx}' for idx in range(1,
                                                     7)]] = df_redcap.loc[(df_redcap.gq6_complete == 2),
                                                                          [f'gq6_{idx}' for idx in range(1,
                                                                                                         7)]] + 1

        df_redcap.loc[(df_redcap.big_5_inventory_complete == 2),
                      [f'tipi_{idx}' for idx in range(1,
                                                      11)]] = df_redcap.loc[(df_redcap.big_5_inventory_complete == 2),
                                                                            [f'tipi_{idx}' for idx in range(1,
                                                                                                            11)]] + 1

        # Due to mid-trial changes to REDCap, missing items show up as 0,
        # fixing here
        df_redcap.loc[df_redcap.uls_7 == 0, 'uls_7'] = math.nan

        # Calculate scores locally for all measures
        for measure_param in config.measure_params:
            df_redcap, df_missingitems_measure = commons.DataWrangl.calc_scores(
                df_redcap=df_redcap, measure_param=measure_param,)
            df_missingitems = pd.concat(
                [df_missingitems, df_missingitems_measure], ignore_index=True)

        if df_missingitems.shape[0] != 0:
            path = os.path.join(folders.exports, 'private')
            print(
                f'There are missing items, see {path}\\soap_missing_items.csv.')
            df_missingitems.to_csv(
                os.path.join(
                    path,
                    'soap_missing_items.csv'),
                index=False)

        # Create longform master df
        for measure_param in (
                config.measure_params +
                config.measure_params_intensity):
            df_measure = commons.DataWrangl.get_df_measure(
                df_redcap, measure_param,)
            df_master = pd.concat([df_master, df_measure], ignore_index=True)

        # For Major life changes sum up all post-dose values as question has "since your last dose"
        # and we are interested in total life changes after start of treatment.
        # Store this cummulative score at D28
        df_mlc = df_master[(df_master.measure == 'MLC')
                           & (df_master.tp != 'bsl')]
        df_master = df_master.drop(index=df_mlc.index).reset_index(drop=True)

        df_mlc = df_mlc.groupby('pID')['score'].sum().reset_index()
        df_mlc.insert(loc=df_mlc.shape[1], column='tp', value='D28')
        df_mlc.insert(loc=df_mlc.shape[1], column='instrument', value='MLC')
        df_mlc.insert(loc=df_mlc.shape[1], column='measure', value='MLC')
        df_mlc.insert(
            loc=df_mlc.shape[1],
            column='measure_type',
            value='change')
        df_master = pd.concat([df_master, df_mlc], ignore_index=True)

        # Vitals are special case
        # Misnamed column on REDCap, missing reading number
        df_redcap.rename(
            columns={
                'vs_dose105_hr': 'vs_dose105_hr2'},
            inplace=True)
        df_redcap = commons.DataWrangl.format_bsl_vitals(df_redcap)
        for measure_param in config.measure_params_vitals:
            df_measure = commons.DataWrangl.get_df_vitals(
                df_redcap, measure_param,)
            df_master = pd.concat([df_master, df_measure], ignore_index=True)

        # Add condition / protocol data
        df_condition = DataWrangl.get_df_condition(
            fname_lowdose, fname_highdose)
        df_master = Blinding.add_condition_to_master(
            df_master=df_master,
            df_conds=df_condition)

        # Calculate delta_scores
        # For INDOSE measure no time=0 measure was taken, treat 15min measure
        # as baseline
        df_indose = df_master.loc[(
            df_master.instrument == 'INDOSE')].reset_index(drop=True)
        df_indose = commons.DataWrangl.add_delta_scores(
            df_indose, delta_from_time=15)
        df_nonindose = df_master.loc[(
            df_master.instrument != 'INDOSE')].reset_index(drop=True)
        df_nonindose = commons.DataWrangl.add_delta_scores(df_nonindose)
        df_master = pd.concat([df_indose, df_nonindose], ignore_index=True)

        # Check, organize and save master df
        df_master.score = round(df_master.score, 3)
        df_master.delta_score = round(df_master.delta_score, 3)
        commons.CheckDf.check_master(
            df_master, trial='soap', folder_exports=folders.exports)
        df_master = df_master[[
            'pID',
            'protocol',
            'condition',
            'tp',
            'measure_type',
            'instrument',
            'measure',
            'time',
            'score',
            'delta_score']]

        # Remove participants without any dose
        valid_pIDs = df_master.loc[df_master.tp == 'A0'].pID.unique()
        # this patient has A0 MEQ data for some reason, but actually never
        # dosed
        valid_pIDs = valid_pIDs[valid_pIDs != 1306]
        df_master = df_master.loc[df_master.pID.isin(
            valid_pIDs)].reset_index(drop=True)
        df_master = df_master.loc[df_master.condition !=
                                  'subl_cin_08'].reset_index(drop=True)

        if save != {}:
            df_condition.to_csv(
                os.path.join(
                    folders.miscs,
                    'soap_conditions.csv'),
                index=False)
            df_master.to_csv(
                os.path.join(
                    folders.exports, 'private',
                    save['fname_out']),
                index=False)

        return df_master

    @staticmethod
    def get_df_changeover_cond(df_master, df_conds, **save):
        '''
        Creates a version of the long-form DataFrame with columns indicating which conditions each participant has already received.
        Recalculates delta_score so changes are relative to the previous timepoint instead of baseline.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame.
            df_conds (pd.DataFrame): DataFrame with condition assignments for each participant at each dose timepoint.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df_changeover_cond (pd.DataFrame): Long-form master DataFrame with additional columns indicating prior dose exposure.
        '''

        assert isinstance(df_master, pd.DataFrame)
        assert isinstance(df_conds, pd.DataFrame)

        df_A = df_master.loc[(df_master.tp.isin(
            ['bsl', 'A28']))].reset_index(drop=True)
        df_A = commons.DataWrangl.add_delta_scores(df_A, delta_from_tp='bsl')
        df_A = df_A.loc[(df_A.tp.isin(['A28']))].reset_index(drop=True)

        df_B = df_master.loc[(df_master.tp.isin(
            ['A28', 'B28']))].reset_index(drop=True)
        df_B = commons.DataWrangl.add_delta_scores(df_B, delta_from_tp='A28')
        df_B = df_B.loc[(df_B.tp.isin(['B28']))].reset_index(drop=True)

        df_C = df_master.loc[(df_master.tp.isin(
            ['B28', 'C28']))].reset_index(drop=True)
        df_C = commons.DataWrangl.add_delta_scores(df_C, delta_from_tp='B28')
        df_C = df_C.loc[(df_C.tp.isin(['C28']))].reset_index(drop=True)

        df_D = df_master.loc[(df_master.tp.isin(
            ['C28', 'D28']))].reset_index(drop=True)
        df_D = commons.DataWrangl.add_delta_scores(df_D, delta_from_tp='C28')
        df_D = df_D.loc[(df_master.tp.isin(['D28']))].reset_index(drop=True)

        df_changeover_cond = pd.concat(
            [df_A, df_B, df_C, df_D], ignore_index=True)
        df_changeover_cond = df_changeover_cond.loc[df_changeover_cond.condition.isin(
            config.conditions)].reset_index(drop=True)

        df_changeover_cond.insert(
            loc=len(
                df_changeover_cond.columns),
            column='did_subl_cin_02',
            value=False)
        df_changeover_cond.insert(
            loc=len(
                df_changeover_cond.columns),
            column='did_subl_cin_04',
            value=False)
        df_changeover_cond.insert(
            loc=len(
                df_changeover_cond.columns),
            column='did_oral_cin_18',
            value=False)
        df_changeover_cond.insert(
            loc=len(
                df_changeover_cond.columns),
            column='did_oral_bin_25',
            value=False)

        for row in df_conds.itertuples():
            pID = row.participant_id
            cond_A = row.A0
            cond_B = row.B0
            cond_C = row.C0
            cond_D = row.D0

            df_changeover_cond.loc[(df_changeover_cond.pID == pID) & (
                df_changeover_cond.tp.isin(['B28', 'C28', 'D28'])), f'did_{cond_A}'] = True
            df_changeover_cond.loc[(df_changeover_cond.pID == pID) & (
                df_changeover_cond.tp.isin(['C28', 'D28'])), f'did_{cond_B}'] = True
            df_changeover_cond.loc[(df_changeover_cond.pID == pID) & (
                df_changeover_cond.tp.isin(['D28'])), f'did_{cond_C}'] = True

        df_changeover_cond = df_changeover_cond[[
            'pID',
            'instrument',
            'measure',
            'tp',
            'condition',
            'did_subl_cin_02',
            'did_subl_cin_04',
            'did_oral_cin_18',
            'did_oral_bin_25',
            'score',
            'delta_score',]]

        if save != {}:
            df_changeover_cond.to_csv(
                os.path.join(
                    folders.exports,
                    save['fname_out']),
                index=False)

        return df_changeover_cond

    @staticmethod
    def get_df_dosedates(df_redcap, df_conds, **save):
        '''
        Creates a DataFrame with the date of every dose for each participant, including condition assignments for each session.

        Args:
            df_redcap (pd.DataFrame): REDCap export DataFrame.
            df_conds (pd.DataFrame): DataFrame with condition assignments for each participant at A0/B0/C0/D0.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df_dosedates (pd.DataFrame): DataFrame with date and condition for each dose session.
        '''

        assert isinstance(df_redcap, pd.DataFrame)
        assert isinstance(df_conds, pd.DataFrame)

        df_dosedates = commons.DataWrangl.get_df_dosedates(
            df_redcap=df_redcap,
            col_date='report_date',
            dose_tps=['A0', 'B0', 'C0', 'D0',],)

        df_conds = df_conds.rename(columns={'participant_id': 'pID', })
        df_conds = pd.melt(
            df_conds,
            id_vars=['pID'],
            value_vars=['A0', 'B0', 'C0', 'D0'],
            var_name='tp',
            value_name='condition')

        df_dosedates = pd.merge(df_dosedates, df_conds)
        df_dosedates['date'] = df_dosedates['date'].dt.date  # Strips time

        df_dosedates = df_dosedates.dropna()
        df_dosedates = df_dosedates.drop_duplicates()
        df_dosedates = df_dosedates.reset_index(drop=True)

        if save != {}:
            df_dosedates.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)

        return df_dosedates

    @staticmethod
    def get_df_aes_persession(df_aes, df_dosedates, **save):
        '''
        Summarizes adverse events (AEs) per session by merging AE data with dose session dates.

        For each participant and session (tp), counts the number of AEs, the sum of AE severities, and the maximum AE severity.
        Only AEs with 'Possible', 'Probable', or 'Definite' related_drug values are included. Severity is mapped to integers (Mild=1, Moderate=2, Severe=3).

        Args:
            df_aes (pd.DataFrame): DataFrame of AEs, must include columns 'pID', 'tp', 'related_drug', and 'severity'.
            df_dosedates (pd.DataFrame): DataFrame with session dates, must include 'pID' and 'tp'.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df_res (pd.DataFrame): DataFrame with columns for number of AEs ('aes_n'), sum severity ('aes_sumsev'), and max severity ('aes_maxsev') for each session.
        '''

        df_aes = df_aes.loc[df_aes.related_drug.isin(
            ['Possible', 'Probable', 'Definite',])]
        df_aes['severity'] = df_aes['severity'].replace(
            {'Mild': 1, 'Moderate': 2, 'Severe': 3})

        df_res = df_dosedates.copy()
        df_res['aes_n'] = 0
        df_res['aes_sumsev'] = 0
        df_res['aes_maxsev'] = 0

        for row in df_res.itertuples():
            df_res.loc[((df_res.pID == row.pID) & (df_res.tp == row.tp)), 'aes_n'] = \
                df_aes.loc[(df_aes.pID == row.pID) & (df_aes.tp == row.tp)].shape[0]

            df_res.loc[((df_res.pID == row.pID) & (df_res.tp == row.tp)), 'aes_sumsev'] = \
                df_aes.loc[(df_aes.pID == row.pID) & (df_aes.tp == row.tp)].severity.sum()

            df_res.loc[((df_res.pID == row.pID) & (df_res.tp == row.tp)), 'aes_maxsev'] = \
                df_aes.loc[(df_aes.pID == row.pID) & (df_aes.tp == row.tp)].severity.max()

        df_res.loc[df_res.aes_maxsev.isna(), 'aes_maxsev'] = 0
        if save:
            df_res.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)

        return df_res

    @staticmethod
    def get_df_condition(fname_lowdose, fname_highdose):
        '''
        Constructs a DataFrame of condition assignments for both the low- and high-dose protocols, using the provided blinding sheets.

        Args:
            fname_lowdose (str): Filename of low-dose blinding sheet (assumed to be in folders.data).
            fname_highdose (str): Filename of high-dose blinding sheet (assumed to be in folders.data).

        Returns:
            df_condition (pd.DataFrame): Condition assignments for each participant and session.
        '''

        assert isinstance(fname_lowdose, str)
        assert isinstance(fname_highdose, str)

        # Use Raana's function to construct unblinding sheets
        df_condition_low_protocol = pd.read_excel(io=os.path.join(
            folders.data, fname_lowdose), sheet_name="Sheet2")
        df_condition_low_protocol = Blinding.clean_unblinding_sheet(
            df=df_condition_low_protocol, grp_var="rand  #", low_dose=True)
        df_condition_low_protocol['protocol'] = 'low_dose'
        df_condition_high_protocol = pd.read_excel(io=os.path.join(
            folders.data, fname_highdose), sheet_name='Sheet2')
        df_condition_high_protocol = Blinding.clean_unblinding_sheet(
            df=df_condition_high_protocol, grp_var="rand  #", low_dose=False)
        df_condition_high_protocol['protocol'] = 'high_dose'

        df_condition = pd.concat(
            [df_condition_low_protocol, df_condition_high_protocol])
        df_condition = df_condition.replace({
            'PEX10 25mg': 'oral_bin_25',  # PEX10: oral psilocybin
            'PEX20 17.5mg': 'oral_cin_18',  # PEX20: oral psilocin
            'PEX30 2.18mg': 'subl_cin_02',  # PEX30: sublingual psilocin
            'PEX30 4.36mg': 'subl_cin_04',
            'PEX30 8mg': 'subl_cin_08', })

        # 1255's and 1349's first assignments were voided due to drug expiry,
        # remove those rows
        df_condition.reset_index(drop=True, inplace=True)
        idx_rm = df_condition.loc[(df_condition.participant_id == 1255) & (
            df_condition.A0 == 'subl_cin_04')].index
        assert len(idx_rm) == 1
        df_condition.drop(index=idx_rm[0], inplace=True)

        df_condition.reset_index(drop=True, inplace=True)
        idx_rm = df_condition.loc[(df_condition.participant_id == 1349) & (
            df_condition.A0 == 'subl_cin_04')].index
        assert len(idx_rm) == 1
        df_condition.drop(index=idx_rm[0], inplace=True)

        df_condition.reset_index(drop=True, inplace=True)
        return df_condition


class Blinding():
    ''' These functions are lifted from Raana's notebooks '''

    @staticmethod
    def clean_unblinding_sheet(
            df: pd.DataFrame,
            grp_var: str,
            low_dose: bool) -> pd.DataFrame:
        '''
        Cleans and reshapes visually organized unblinding Excel sheets into analysis-friendly DataFrames for further processing.

        Args:
            df (pd.DataFrame): the raw dataframe read in from the unblinding sheet
            grp_var (str): the column containing values used to identify related rows of unblinding data
            low_dose (bool): is unblinding sheet from low (or high) protocol dose?

        Returns:
            df (pd.DataFrame): analysis-friendly df of conditions of each patients at each tp
        '''

        assert isinstance(df, pd.DataFrame)
        assert isinstance(grp_var, str)
        assert isinstance(low_dose, bool)

        # consolidate each split row of data into one row
        df["rand  #"] = df["rand  #"].ffill()
        df = df.ffill(limit=1)
        df = df.drop_duplicates(subset=grp_var, keep="last", ignore_index=True)

        # recode dose session types to shorthand
        df = df.rename(
            columns={
                "first session": "A0",
                "second session": "B0",
                "third session": "C0",
                "fourth session": "D0"})

        for c in ["A0", "B0", "C0", "D0"]:
            df[c] = df[c].str.strip()
            df[c].replace(r'\n', '', regex=True, inplace=True)

        low_dose_rename = {
            "one 25mg oral psilocybin capsule plus 2 placebo sublingual tablets:  one PEX010 25mg cap  and two PCBT for PEX030": "PEX10 25mg",
            "one 25mg oral psilocybin capsule plus 1 placebo sublingual tablet:  one PEX010 25mg cap  and one PCBT for PEX030 (modified 04AUAG2022)": "PEX10 25mg",
            "one 17.5 mg oral psilocin capsule plus 1 placebo sublingual tablets:  one PEX020 17.5mg cap  and one PCBT for PEX030 (modified 04AUG2022": "PEX20 17.5mg",
            "one  placebo capsule plus one 2.18mg sublingual psilocin tablet one placebo for PEX010 +  one PEX030 2.18mg (modified 04AUG2022)": "PEX30 2.18mg",
            "If patient qualifies based on earlier resonse to low dose: Blinded 4.36mg SL psilocin dose:  To Be determined": "PEX30 4.36mg",
            "see higher dose rando log": pd.NA}
        high_dose_rename = {
            "PSILOCYBIN 25MG ORALone 25mg oral psilocybin capsule plus 2 placebo sublingual tablets:  one PEX010 25mg cap and two PCBT for PEX030 SLT": "PEX10 25mg",
            "PSILOCYIN  17.5 MG ORALone 17.5 mg oral psilocin capsule plus 2 placebo sublingual tablets:  one PEX020 17.5mg cap and two PCBT for PEX030 SLT": "PEX20 17.5mg",
            "PSILOCIN 4.36mg  SUBLINGUALone  placebo capsule plus two 2.18mg psilocin SL tablets:one placebo for PEX010 (or PEX020) cap +  TWO PEX030 2.18mg SLT": "PEX30 4.36mg",
            "PSILOCIN 8mg  SUBLINGUALOne  placebo  for PEX010 (or PEX020) one PCBT for PEX030 SLT +  one PEX030 8.75mg SLT": "PEX30 8mg"}

        if low_dose:
            df = df.replace(to_replace=low_dose_rename)
        else:
            df = df.replace(to_replace=high_dose_rename)

        # remove rows of unassigned permutations
        df.loc[(df['subject number'] == ' '), 'subject number'] = math.nan
        df = df.dropna(subset='subject number')

        # rename pt ID column and set data type to int
        df["subject number"] = df["subject number"].apply(
            lambda s: s.strip("SOAP"))
        df["subject number"] = df["subject number"].astype(int)
        df = df.rename(columns={'subject number': "participant_id"})

        return df[["participant_id", "A0", "B0", "C0", "D0"]]

    @staticmethod
    def add_condition_to_master(df_master, df_conds):
        '''
        Adds condition and protocol columns to the master DataFrame based on participant assignments.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame.
            df_conds (pd.DataFrame): DataFrame with condition assignments for each participant at each dose timepoint.

        Returns:
            df_master (pd.DataFrame): Long-form master DataFrame with added 'protocol' and 'condition' columns.
        '''

        assert isinstance(df_master, pd.DataFrame)
        assert isinstance(df_conds, pd.DataFrame)

        df_master['protocol'] = None
        df_master['condition'] = None

        for row in df_conds.itertuples():
            df_master.loc[(df_master.pID == row.participant_id),
                          'protocol'] = row.protocol

            df_master.loc[(df_master.pID == row.participant_id) & (
                df_master.tp.isin(['A0', 'A1', 'A28'])), 'condition'] = row.A0
            df_master.loc[(df_master.pID == row.participant_id) & (
                df_master.tp.isin(['B0', 'B1', 'B28'])), 'condition'] = row.B0
            df_master.loc[(df_master.pID == row.participant_id) & (
                df_master.tp.isin(['C0', 'C1', 'C28'])), 'condition'] = row.C0
            df_master.loc[(df_master.pID == row.participant_id) & (
                df_master.tp.isin(['D0', 'D1', 'D28'])), 'condition'] = row.D0

        return df_master


class Analysis():
    ''' Functions associated with statistical analysis and summary of SOAP trial data.'''

    @staticmethod
    def get_indose_metrics(df_master, absolute_delta=False, **save):
        '''
        Computes summary metrics for in-dose measures (e.g., VITALS and INDOSE) for each participant, timepoint, and measure.

        Metrics calculated include:
            - max: Maximum value
            - avg: Average value
            - auc: Area under the curve
            - spd: Speed (max intensity divided by hours to reach max)
            - tmax: Time spent at maximum intensity
            - dmax: Maximum delta score

        Args:
            df_master (pd.DataFrame): Long-form DataFrame containing all measures and metadata.
            absolute_delta (bool): If True, uses the absolute value when calculating delta_max.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df_res (pd.DataFrame): DataFrame of computed metrics for each participant, timepoint, and measure.
        '''

        assert isinstance(df_master, pd.DataFrame)
        assert isinstance(absolute_delta, bool)

        measures_vitals = df_master.loc[(
            df_master.instrument == 'VITALS')].measure.unique().tolist()
        measures_indose = df_master.loc[(
            df_master.instrument == 'INDOSE')].measure.unique().tolist()
        measures = measures_indose + measures_vitals
        tps = ['A0', 'B0', 'C0', 'D0']
        pIDs = df_master.pID.unique()
        rows = []

        for measure, tp, pID in itertools.product(measures, tps, pIDs):

            # Create a small dataframe that only has data from a given
            # patient/tp/measure
            df_tmp = df_master[(df_master.measure == measure) & (
                df_master.pID == pID) & (df_master.tp == tp)]
            df_tmp = df_tmp.loc[df_tmp.time != 0]
            if df_tmp.shape[0] == 0:
                continue

            # Extract condition / instrument data
            assert len(df_tmp.condition.unique().tolist()) == 1
            condition = df_tmp.condition.unique().tolist()[0]
            assert len(df_tmp.instrument.unique().tolist()) == 1
            instrument = df_tmp.instrument.unique().tolist()[0]

            # Extract summary variables
            max = df_tmp.score.max()
            avg = float(round((df_tmp.score.mean()), 2))
            auc = np.trapz(y=df_tmp.score, x=df_tmp.time)
            first_max_row = df_tmp[df_tmp['score'] == max].iloc[0]
            time_to_max = first_max_row['time'] / 60
            # max intensity / hours to reach max int
            spd = round(max / time_to_max, 2)
            if measure in ['INDOSE_facInt', 'INDOSE_patInt']:
                tmax = sum(df_tmp.score == 10)
            else:
                tmax = math.nan

            # Get delta max
            dmax = math.nan
            if not all([math.isnan(delta_score)
                       for delta_score in df_tmp['delta_score']]):
                if absolute_delta:
                    idx_dmax = df_tmp['delta_score'].abs().idxmax()
                else:
                    idx_dmax = df_tmp['delta_score'].idxmax()
                dmax = df_tmp.loc[idx_dmax, 'delta_score']

            rows.append([pID, tp, condition, instrument, measure,
                        avg, max, dmax, auc, spd, time_to_max, tmax])

        df_res = pd.DataFrame(columns=[
            'pID',
            'tp',
            'condition',
            'instrument',
            'measure',
            'avg',  # average value
            'max',  # max value
            'dmax',  # delta max
            'auc',  # area under the curve
            'spd',  # speed at which max was reached; i.e. max intensity / hours to reach max int
            't2max',  # time to max; i.e hours to reach max int
            'tmax',  # time at max intensity

        ], data=rows)

        if save != {}:
            df_res.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)

        return df_res

    @staticmethod
    def get_indose_mle_stats(
            df_indose_metrics,
            metrics=[
                'avg',
                'max',
                'auc',
                't2max',
                'spd',
                'tmax'],
            **save):
        '''
        Fits mixed effects models (using statsmodels' mixedlm) for each in-dose measure and metric,
        rotating the baseline (reference) category for 'condition' through all possible values.

        For each combination of measure, metric, and baseline, a mixed effects model is fit:
            metric ~ condition
        with random intercepts for participant ID ('pID').
        The results include coefficients, standard errors, confidence intervals, p-values, and the reference level.

        Args:
            df_indose_metrics (pd.DataFrame): DataFrame with metrics of in-dose measures.
            metrics (list): List of metrics to be modeled.
            save (dict, optional): If provided, results are saved to disk.

        Returns:
            df_stats (pd.DataFrame): DataFrame with model results for all baselines.
        '''

        assert isinstance(df_indose_metrics, pd.DataFrame)
        assert isinstance(metrics, list)

        df_ress = []
        df_indose_metrics = df_indose_metrics.loc[(
            df_indose_metrics.condition.isin(config.conditions))]
        categories = config.conditions

        for measure, metric, rotate in itertools.product(
                df_indose_metrics.measure.unique(), metrics, range(4)):

            if (metric == 'tmax') and ('VITALS' in measure):
                continue

            categories = categories[-rotate:] + categories[:-rotate]
            df_indose_metrics['condition'] = df_indose_metrics['condition'].astype(
                pd.api.types.CategoricalDtype(
                    categories=categories,
                    ordered=True))
            df_model = df_indose_metrics.loc[(
                df_indose_metrics.measure == measure)].reset_index(drop=True)

            model = smf.mixedlm(
                f'{metric} ~ condition',
                df_model,
                groups=df_model['pID'])

            df = pd.DataFrame(model.fit().summary().tables[1])
            df.insert(
                loc=len(
                    df.columns),
                column='formula',
                value=model.formula)
            df.insert(
                loc=len(
                    df.columns),
                column='ref_level',
                value=categories[0])
            df.insert(loc=len(df.columns), column='measure', value=measure)
            df.insert(
                loc=len(
                    df.columns),
                column='did_converge',
                value=model.fit().converged)
            df.reset_index(inplace=True)
            df_ress.append(df)

        # Construct final results df
        df = pd.concat(df_ress, ignore_index=True)
        df = df.rename(columns={
            'index': 'term',
            'Coef.': 'est',
            'Std.Err.': 'se',
            'z': 'z',
            'P>|z|': 'p',
            '[0.025': 'ci_low',
            '0.975]': 'ci_high',
            'formula': 'formula', })

        df.est = pd.to_numeric(df['est'])
        df.se = pd.to_numeric(df['se'])
        df.ci_low = pd.to_numeric(df['ci_low'])
        df.ci_high = pd.to_numeric(df['ci_high'])
        df.p = pd.to_numeric(df['p'])

        df = df[['formula', 'ref_level', 'measure', 'did_converge',
                 'term', 'est', 'se', 'ci_low', 'ci_high', 'p']]
        df['sig'] = df['p'].apply(commons.Helpers.sig_marking)

        if save != {}:
            df.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)

        return df

    @staticmethod
    def get_postdose_mle_stats(df_master, **save):
        '''
        Fits mixed effects models for post-dose measures, rotating the baseline (reference) category for 'condition' through all possible values.

        For each combination of measure and baseline, a mixed effects model is fit:
            score ~ condition
        with random intercepts for participant ID ('pID').

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame containing post-dose measures.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df (pd.DataFrame): DataFrame with model results including coefficients, p-values, and convergence status.
        '''

        assert isinstance(df_master, pd.DataFrame)

        df_ress = []
        df_master = df_master.loc[(
            df_master.condition.isin(config.conditions))]
        categories = config.conditions

        for measure, rotate in itertools.product(
                df_master[(df_master.measure_type == 'post_dose')].measure.unique(), range(4)):

            categories = categories[-rotate:] + categories[:-rotate]
            df_master['condition'] = df_master['condition'].astype(
                pd.api.types.CategoricalDtype(
                    categories=categories,
                    ordered=True))
            df_model = df_master.loc[(
                df_master.measure == measure)].reset_index(drop=True)

            model = smf.mixedlm(
                f'score ~ condition',
                df_model,
                groups=df_model['pID'])

            df = pd.DataFrame(model.fit().summary().tables[1])
            df.insert(
                loc=len(
                    df.columns),
                column='formula',
                value=model.formula)
            df.insert(
                loc=len(
                    df.columns),
                column='ref_level',
                value=categories[0])
            df.insert(loc=len(df.columns), column='measure', value=measure)
            df.insert(
                loc=len(
                    df.columns),
                column='did_converge',
                value=model.fit().converged)
            df.reset_index(inplace=True)
            df_ress.append(df)

        # Construct final results df
        df = pd.concat(df_ress, ignore_index=True)
        df = df.rename(columns={
            'index': 'term',
            'Coef.': 'est',
            'Std.Err.': 'se',
            'z': 'z',
            'P>|z|': 'p',
            '[0.025': 'ci_low',
            '0.975]': 'ci_high',
            'formula': 'formula', })

        df.est = pd.to_numeric(df['est'])
        df.se = pd.to_numeric(df['se'])
        df.ci_low = pd.to_numeric(df['ci_low'])
        df.ci_high = pd.to_numeric(df['ci_high'])
        df.p = pd.to_numeric(df['p'])

        df = df[['formula', 'ref_level', 'measure', 'term', 'est',
                 'se', 'ci_low', 'ci_high', 'p', 'did_converge']]
        df['sig'] = df['p'].apply(commons.Helpers.sig_marking)

        if save != {}:
            df.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)

        return df

    @staticmethod
    def get_changeover_trt_mle(df_master, **save):
        '''
        Fits mixed effects models for change measures comparing pre- vs. post-treatment scores.
        Treatment refers to the full 3/4 dose course, comparing baseline vs C28 and D28.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df_changeover_trt_mle (pd.DataFrame): DataFrame with model results including coefficients, p-values, and Bonferroni-adjusted p-values.
        '''

        assert isinstance(df_master, pd.DataFrame)
        change_measures = df_master.loc[df_master.measure_type ==
                                        'change'].measure.unique()

        df_master['tp'] = df_master['tp'].astype(
            pd.api.types.CategoricalDtype(
                categories=['bsl', 'C28', 'D28'],
                ordered=True))

        # Construct MLE model of each measure at each tp
        df_model_stats_list = []
        for pep, measure in itertools.product(['C28', 'D28'], change_measures):

            if measure == 'STAR-P':
                continue  # has no baseline
            if (measure == 'MLC') & (pep == 'C28'):
                continue  # MLC scores were only taken at D28

            df_model_data = df_master.loc[
                (df_master.tp.isin(['bsl', pep])) &
                (df_master.measure == measure)]

            colidx = df_model_data.columns.get_loc('tp')
            df_model_data.iloc[:, colidx] = df_model_data.iloc[:, colidx].astype(
                pd.api.types.CategoricalDtype(
                    categories=['bsl', pep],
                    ordered=True))

            model = smf.mixedlm(
                f'score ~ tp',
                df_model_data,
                groups=df_model_data['pID'])

            df_model_stats = pd.DataFrame(model.fit().summary().tables[1])
            df_model_stats.insert(
                loc=len(
                    df_model_stats.columns),
                column='formula',
                value=model.formula)
            df_model_stats.insert(
                loc=len(
                    df_model_stats.columns),
                column='measure',
                value=measure)
            df_model_stats.insert(
                loc=len(
                    df_model_stats.columns),
                column='did_converge',
                value=model.fit().converged)
            df_model_stats.reset_index(inplace=True)
            df_model_stats_list.append(df_model_stats)

        # Organize
        df_changeover_trt_mle = pd.concat(
            df_model_stats_list, ignore_index=True)
        df_changeover_trt_mle.rename(columns={
            'index': 'term',
            'Coef.': 'est',
            'Std.Err.': 'se',
            'P>|z|': 'p',
            '[0.025': 'ci_low',
            '0.975]': 'ci_high',
            'formula': 'formula', }, inplace=True)

        # Convert columns to numeric
        for col in ['est', 'se', 'p', 'ci_low', 'ci_high',]:
            df_changeover_trt_mle[col] = pd.to_numeric(
                df_changeover_trt_mle[col], errors='coerce')

        # Add significance markers
        df_changeover_trt_mle['sig'] = \
            df_changeover_trt_mle['p'].apply(commons.Helpers.sig_marking)

        # Add Bonferoni adjusted p-values
        n_models = int((df_changeover_trt_mle.term == 'Intercept').sum())
        df_changeover_trt_mle = Analysis.add_adjusted_pvals(
            df_changeover_trt_mle,
            cols_p=['p'],
            bonferroni_factor=n_models)

        # Save and return
        df_changeover_trt_mle = df_changeover_trt_mle[['measure',
                                                       'formula',
                                                       'did_converge',
                                                       'term',
                                                       'est',
                                                       'se',
                                                       'ci_low',
                                                       'ci_high',
                                                       'p',
                                                       'sig',
                                                       'p_adj',
                                                       'p_adj_sig']]
        if save != {}:
            df_changeover_trt_mle.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)
        return df_changeover_trt_mle

    @staticmethod
    def get_changeover_cond_ttest(df_changeover_cond, **save):
        '''
        Calculates one-sample t-tests for change measures (delta_score) pre- vs. post-dose for each condition.

        Args:
            df_changeover_cond (pd.DataFrame): Long-form DataFrame with additional columns about past doses.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df_change_ttests (pd.DataFrame): DataFrame with t-test results including p-values and significance markers.
        '''

        assert isinstance(df_changeover_cond, pd.DataFrame)

        df_change_ttests = pd.DataFrame(columns=['measure', 'condition', 'p'])

        for measure, condition in itertools.product(
                df_changeover_cond.measure.unique(), config.conditions):

            df_tmp = df_changeover_cond.loc[(df_changeover_cond.measure == measure) & (
                df_changeover_cond.condition == condition)]
            df_tmp = df_tmp.dropna(subset=['delta_score'])
            t_test = stats.ttest_1samp(df_tmp.delta_score, popmean=0)
            df_change_ttests.loc[df_change_ttests.shape[0]] = {
                'measure': measure,
                'condition': condition,
                'p': round(t_test.pvalue, 4), }

        df_change_ttests['sig'] = df_change_ttests['p'].apply(
            commons.Helpers.sig_marking)

        if save != {}:
            df_change_ttests.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)

        return df_change_ttests

    @staticmethod
    def get_changeover_cond_mle(df_changeover_cond, **save):
        '''
        Fits mixed effects models to each change-type measure for pre- vs. post-dose comparisons across all doses and conditions.
        Models include random effects for participant ID and fixed effects for condition and prior dose exposure.

        Args:
            df_changeover_cond (pd.DataFrame): Long-form DataFrame with additional columns about past doses.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df_change_mle (pd.DataFrame): DataFrame with model results including coefficients, p-values, and convergence status.
        '''

        assert isinstance(df_changeover_cond, pd.DataFrame)

        df_changeover_cond.dropna(
            subset=[
                'pID',
                'tp',
                'delta_score'],
            inplace=True)
        df_changeover_cond.reset_index(drop=True, inplace=True)
        df_changeover_cond['condition'] = df_changeover_cond['condition'].astype(
            pd.api.types.CategoricalDtype(
                categories=[
                    'subl_cin_02',
                    'subl_cin_04',
                    'oral_cin_18',
                    'oral_bin_25',
                ],
                ordered=True))

        df_change_mle = pd.DataFrame()

        for measure in df_changeover_cond.measure.unique():

            df_tmp = df_changeover_cond.loc[(
                df_changeover_cond.measure == measure)]
            m1 = smf.mixedlm('delta_score ~ condition',
                             df_tmp, groups=df_tmp['pID'])
            m2 = smf.mixedlm(
                'delta_score ~ condition + did_subl_cin_02 + did_subl_cin_04 + did_oral_cin_18 + did_oral_bin_25',
                df_tmp,
                groups=df_tmp['pID'])

            df1 = pd.DataFrame(m1.fit().summary().tables[1])
            df1.insert(
                loc=len(
                    df1.columns),
                column='formula',
                value=m1.formula)
            df1.insert(loc=len(df1.columns), column='measure', value=measure)
            df1.insert(
                loc=len(
                    df1.columns),
                column='did_converge',
                value=m1.fit().converged)
            df1.reset_index(inplace=True)

            df2 = pd.DataFrame(m2.fit().summary().tables[1])
            df2.insert(
                loc=len(
                    df2.columns),
                column='formula',
                value=m2.formula)
            df2.insert(loc=len(df2.columns), column='measure', value=measure)
            df2.insert(
                loc=len(
                    df2.columns),
                column='did_converge',
                value=m2.fit().converged)
            df2.reset_index(inplace=True)

            df_change_mle = pd.concat(
                [df_change_mle, df1, df2], ignore_index=False)

        # Clean up
        df_change_mle = df_change_mle.rename(columns={
            'index': 'term',
            'Coef.': 'est',
            'Std.Err.': 'se',
            'z': 'z',
            'P>|z|': 'p',
            '[0.025': 'ci_low',
            '0.975]': 'ci_high',
            'formula': 'formula', })

        df_change_mle.est = pd.to_numeric(df_change_mle['est'])
        df_change_mle.se = pd.to_numeric(df_change_mle['se'])
        df_change_mle.ci_low = pd.to_numeric(df_change_mle['ci_low'])
        df_change_mle.ci_high = pd.to_numeric(df_change_mle['ci_high'])
        df_change_mle.p = pd.to_numeric(df_change_mle['p'])

        df_change_mle = df_change_mle[['formula',
                                       'measure',
                                       'did_converge',
                                       'term',
                                       'est',
                                       'se',
                                       'ci_low',
                                       'ci_high',
                                       'p']]
        df_change_mle['sig'] = df_change_mle['p'].apply(
            commons.Helpers.sig_marking)

        if save != {}:
            df_change_mle.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)

        return df_change_mle

    @staticmethod
    def get_aes_stats(
            df_aes_persession,
            formula='aes_n~condition',
            family=statsmodels.genmod.families.Poisson(),
            **save):
        '''
        Fits generalized estimating equations (GEE) models to adverse events (AEs) data per dosing session.
        Rotates through different reference levels for condition comparisons.

        Args:
            df_aes_persession (pd.DataFrame): DataFrame with AE summaries per session (rows = dose timepoints).
            formula (str): Formula used for the model (default: 'aes_n~condition').
            family (statsmodels family): Distribution family for the model (default: Poisson).
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df (pd.DataFrame): DataFrame summarizing GEE model results for each reference level.
        '''

        assert isinstance(df_aes_persession, pd.DataFrame)
        assert isinstance(formula, str)

        # Remove 8mg dose, we only have 2 data points and lead to convergence
        # issues
        df_aes_persession = df_aes_persession.loc[df_aes_persession.condition != 'subl_cin_08']
        dfs = []

        for ref_level in [
            'subl_cin_02',
            'subl_cin_04',
            'oral_bin_25',
                'oral_cin_18']:

            if ref_level == 'subl_cin_02':
                df = df_aes_persession.copy()
                df['condition'] = df['condition'].astype(
                    pd.api.types.CategoricalDtype(
                        categories=[
                            'subl_cin_02',
                            'subl_cin_04',
                            'oral_cin_18',
                            'oral_bin_25'],
                        ordered=True))
            elif ref_level == 'subl_cin_04':
                df = df_aes_persession.copy()
                df['condition'] = df['condition'].astype(
                    pd.api.types.CategoricalDtype(
                        categories=[
                            'subl_cin_04',
                            'subl_cin_02',
                            'oral_cin_18',
                            'oral_bin_25'],
                        ordered=True))
            elif ref_level == 'oral_bin_25':
                df = df_aes_persession.copy()
                df['condition'] = df['condition'].astype(
                    pd.api.types.CategoricalDtype(
                        categories=[
                            'oral_bin_25',
                            'oral_cin_18',
                            'subl_cin_04',
                            'subl_cin_02'],
                        ordered=True))
            elif ref_level == 'oral_cin_18':
                df = df_aes_persession.copy()
                df['condition'] = df['condition'].astype(
                    pd.api.types.CategoricalDtype(
                        categories=[
                            'oral_cin_18',
                            'oral_bin_25',
                            'subl_cin_04',
                            'subl_cin_02'],
                        ordered=True))
            else:
                assert False

            # Construct model
            model = statsmodels.genmod.generalized_estimating_equations.GEE.from_formula(
                formula,
                groups='pID',
                data=df,
                cov_struct=statsmodels.genmod.cov_struct.Exchangeable(),
                family=family).fit()

            # Extract and format summary df
            df_res = pd.DataFrame(model.summary().tables[1])
            df_res.rename(columns=df_res.iloc[0], inplace=True)
            df_res.drop(df_res.index[0], inplace=True)
            df_res.insert(
                loc=len(
                    df_res.columns),
                column='ref_level',
                value=ref_level)
            df_res.insert(
                loc=len(
                    df_res.columns),
                column='formula',
                value=formula)
            df_res.insert(
                loc=len(
                    df_res.columns), column='did_converge', value=bool(
                    model.converged))
            df_res.columns = df_res.columns.astype(str)
            df_res.reset_index(drop=True, inplace=True)
            df_res = df_res.rename(columns={
                '': 'term',
                'coef': 'est',
                'std err': 'se',
                'z': 'z',
                'P>|z|': 'p',
                '[0.025': 'ci_low',
                '0.975]': 'ci_high', })
            dfs.append(df_res)

        # Concatanate and clean up
        df = pd.concat(dfs, ignore_index=True)
        df = df[['formula', 'ref_level', 'term', 'est', 'se',
                 'z', 'p', 'ci_low', 'ci_high', 'did_converge']]

        if save != {}:
            df.to_csv(
                os.path.join(
                    save['dir_out'], 
                    f'{save['fname_prefix']}.csv'), index=False)

        return df

    @staticmethod
    def add_adjusted_pvals(df_stats, cols_p, bonferroni_factor):
        '''
        Calculates Bonferroni-adjusted p-values for multiple statistical tests and marks significance.

        Args:
            df_stats (pd.DataFrame): DataFrame containing test statistics and p-values.
            cols_p (list): List of column names in df_stats containing p-values to adjust.
            bonferroni_factor (int): The number of comparisons to correct for.

        Returns:
            df_stats (pd.DataFrame): df_stats with additional columns for adjusted p-values and significance marks.
        '''

        assert isinstance(df_stats, pd.DataFrame)
        assert isinstance(cols_p, list)
        assert isinstance(bonferroni_factor, int)

        for col_p in cols_p:
            df_stats[f'{col_p}_adj'] = df_stats[col_p] * bonferroni_factor
            df_stats.loc[(df_stats[f'{col_p}_adj'] > 1), f'{col_p}_adj'] = 1
            df_stats[f'{col_p}_adj_sig'] = df_stats[f'{col_p}_adj'].apply(
                commons.Helpers.sig_marking)

        return df_stats

    @staticmethod
    def get_crosstrial_stats(df_master, df_psilodep2, **save):
        '''
        Compares measures shared between SOAP and psilodep2 trials using mixed effects models.

        Args:
            df_master (pd.DataFrame): Long-form DataFrame of SOAP trial data.
            df_psilodep2 (pd.DataFrame): Long-form DataFrame of psilodep2 trial data.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df (pd.DataFrame): DataFrame with cross-trial comparison statistics.
        '''

        df_soap = df_master.loc[(df_master.condition.isin(config.conditions)) & (
            df_master.measure.isin(['MEQ', 'CEQ', 'EBI']))]
        df_soap['condition'] = 'soap_' + df_soap['condition'].astype(str)
        df_soap.insert(column='trial', value='SOAP', loc=df_soap.shape[1])

        df_psilodep2.insert(
            column='trial',
            value='PDP2',
            loc=df_psilodep2.shape[1])
        df_psilodep2.measure.replace({'MEQ_sum': 'MEQ'}, inplace=True)
        df_psilodep2_E = df_psilodep2.loc[(df_psilodep2.trt == 'E')]
        df_psilodep2_E.insert(
            column='condition',
            value='pd2_oral_bin_1',
            loc=df_psilodep2_E.shape[1])
        df_psilodep2_P = df_psilodep2.loc[(df_psilodep2.trt == 'P')]
        df_psilodep2_P.insert(
            column='condition',
            value='pd2_oral_bin_25',
            loc=df_psilodep2_P.shape[1])

        df = pd.concat([
            df_psilodep2_E, df_psilodep2_P, df_soap])
        df_ress = []

        for ref_level, measure in itertools.product(
                df.condition.unique(), df.measure.unique()):

            # Compare data from Psilodep2 vs SOAP
            df_model = df.loc[(df.measure == measure)]
            model = smf.mixedlm(
                f'score ~ C(condition, Treatment(reference="{ref_level}"))',
                df_model,
                groups=df_model['pID'],
                vc_formula={'trial': '0 + C(trial)', 'tp': '0 + C(tp)'})

            df_summary = pd.DataFrame(model.fit().summary().tables[1])
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='formula',
                value=model.formula)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='ref_level',
                value=ref_level)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='measure',
                value=measure)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='did_converge',
                value=model.fit().converged)
            df_summary.reset_index(inplace=True)
            df_ress.append(df_summary)

        # Construct final results df
        df = pd.concat(df_ress, ignore_index=True)
        df = df.rename(columns={
            'index': 'term',
            'Coef.': 'est',
            'Std.Err.': 'se',
            'z': 'z',
            'P>|z|': 'p',
            '[0.025': 'ci_low',
            '0.975]': 'ci_high',
            'formula': 'formula', })

        df = df[[
            'term',
            'formula',
            'ref_level',
            'measure',
            'est',
            'se',
            'z',
            'ci_low',
            'ci_high',
            'p',
            'did_converge',]]

        if save != {}:
            df.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)

        return df

    @staticmethod
    def get_guess_stats(df_master, **save):
        '''
        Fits logistic regression models to treatment guess data for participants and facilitators.
        Tests whether guesses are better than chance at both fine-grained and coarse-grained levels.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame containing treatment guess data.
            save (dict, optional): Dictionary specifying file output options. If provided, results are saved to disk.

        Returns:
            df (pd.DataFrame): DataFrame with logistic regression results for guess accuracy.
        '''

        dfs = []

        for party in ['pat', 'fac']:

            df = df_master.loc[df_master.measure.isin(
                [f'TrtGuess_{party}_cond', f'TrtGuess_{party}_conf'])]
            df = df.pivot(
                index=[
                    'pID',
                    'condition'],
                columns='measure',
                values='score').reset_index()
            df = df.rename(columns={
                f'TrtGuess_{party}_cond': 'guess',
                f'TrtGuess_{party}_conf': 'conf', })

            df = df.loc[df.condition.isin(
                ['subl_cin_02', 'subl_cin_04', 'oral_cin_18', 'oral_bin_25'])]
            df['condition'] = df['condition'].astype(
                pd.api.types.CategoricalDtype(
                    categories=[
                        'subl_cin_02',
                        'subl_cin_04',
                        'oral_cin_18',
                        'oral_bin_25'],
                    ordered=True))

            df.guess = df.guess.replace({
                1: 'oral_bin_25',
                2: 'oral_cin_18',
                3: 'subl_cin_02',
                4: 'subl_cin_04',
                -1: 'oral_bin_25',
                -2: 'oral_cin_18',
                -3: 'subl_cin_04',
                -4: 'subl_cin_08', })

            df = df.loc[df.guess.isin(
                ['subl_cin_02', 'subl_cin_04', 'oral_cin_18', 'oral_bin_25'])]
            df['guess'] = df['guess'].astype(
                pd.api.types.CategoricalDtype(
                    categories=[
                        'subl_cin_02',
                        'subl_cin_04',
                        'oral_cin_18',
                        'oral_bin_25'],
                    ordered=True))

            # Add binary column: True if condition and guess match, False
            # otherwise
            df['binary'] = (df['condition'] == df['guess']).astype(int)

            # Add coarse-grained condition / guess columns
            df['condition_coarse'] = df['condition'].apply(
                lambda x: 'high' if x in ['oral_bin_25', 'oral_cin_18'] else 'low')
            df['guess_coarse'] = df['guess'].apply(
                lambda x: 'high' if x in [
                    'oral_bin_25', 'oral_cin_18'] else 'low')
            df['binary_coarse'] = (
                df['condition_coarse'] == df['guess_coarse']).astype(int)

            # Fit models
            model_fine = smf.logit(
                'binary ~ 1', data=df).fit(
                cov_type='cluster', cov_kwds={
                    'groups': df['pID']})
            df_summary = pd.DataFrame(model_fine.summary().tables[1])
            df_summary.columns = [
                'term', 'est', 'se', 'z', 'p', 'CI_low', 'CI_high',]

            # Add estimated probability (convert log-odds to probability)
            intercept_coef = model_fine.params[0]  # Get intercept coefficient
            # Get confidence interval bounds
            ci_bounds = model_fine.conf_int().iloc[0]
            # Convert to probability
            estimated_prob = round(1 / (1 + np.exp(-intercept_coef)), 4)
            # Convert standard error to probability scale using delta method
            se_logodds = model_fine.bse[0]  # Standard error on log-odds scale
            # Probability (unrounded for calculation)
            prob = 1 / (1 + np.exp(-intercept_coef))
            prob_se = round(se_logodds * prob * (1 - prob),
                            4)  # Delta method conversion
            # Convert upper CI bound to prob
            prob_ci_low = round(1 / (1 + np.exp(-ci_bounds[1])), 4)
            # Convert lower CI bound to prob
            prob_ci_high = round(1 / (1 + np.exp(-ci_bounds[0])), 4)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='est_prob',
                value=estimated_prob)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='CI_low_prob',
                value=prob_ci_low)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='CI_high_prob',
                value=prob_ci_high)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='SE_prob',
                value=prob_se)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='outcome_handling',
                value='fine_grained')
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='guesser',
                value=party)
            dfs.append(df_summary)

            model_coarse = smf.logit(
                'binary_coarse ~ 1', data=df).fit(
                cov_type='cluster', cov_kwds={
                    'groups': df['pID']})
            df_summary = pd.DataFrame(model_coarse.summary().tables[1])
            df_summary.columns = [
                'term', 'est', 'se', 'z', 'p', 'CI_low', 'CI_high',]

            # Add estimated probability (convert log-odds to probability)
            # Get intercept coefficient
            intercept_coef = model_coarse.params[0]
            # Get confidence interval bounds
            ci_bounds = model_coarse.conf_int().iloc[0]
            # Convert to probability
            estimated_prob = round(1 / (1 + np.exp(-intercept_coef)), 4)
            # Standard error on log-odds scale
            se_logodds = model_coarse.bse[0]
            # Probability (unrounded for calculation)
            prob = 1 / (1 + np.exp(-intercept_coef))
            prob_se = round(se_logodds * prob * (1 - prob),
                            4)  # Delta method conversion
            # Convert upper CI bound to prob
            prob_ci_low = round(1 / (1 + np.exp(-ci_bounds[1])), 4)
            # Convert lower CI bound to prob
            prob_ci_high = round(1 / (1 + np.exp(-ci_bounds[0])), 4)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='est_prob',
                value=estimated_prob)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='CI_low_prob',
                value=prob_ci_low)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='CI_high_prob',
                value=prob_ci_high)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='SE_prob',
                value=prob_se)
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='outcome_handling',
                value='coarse_grained')
            df_summary.insert(
                loc=len(
                    df_summary.columns),
                column='guesser',
                value=party)
            dfs.append(df_summary)

        # Clean up results
        df = pd.concat(dfs, ignore_index=True)
        df = df[['term',
                 'outcome_handling',
                 'guesser',
                 'est',
                 'se',
                 'CI_low',
                 'CI_high',
                 'est_prob',
                 'SE_prob',
                 'CI_low_prob',
                 'CI_high_prob',
                 'p']]
        df = df.iloc[1::2]
        df = df.reset_index(drop=True)
        df.guesser = df.guesser.replace({
            'pat': 'patient',
            'fac': 'facilitator', })

        # Fix column names
        if save != {}:
            df.to_csv(
                os.path.join(
                    save['dir_out'],
                    save['fname_out']),
                index=False)


class Plots():
    ''' Functions to produce plots '''

    @staticmethod
    def draw_indose_trajectory_mean(df_master, **save):
        '''
        Plots the trajectory of in-dose measures (such as VITALS and INDOSE) over time, colored by treatment condition.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame containing all measures and metadata.
            save (dict, optional): Dictionary specifying file output options. If provided, the figure will be saved to disk.
        '''

        assert isinstance(df_master, pd.DataFrame)
        df_master = Helpers.format_conditions(df_master)
        errorbar_offsets = [-4.5, -1.5, 1.5, 4.5]

        conditions = [
            'Oral\npsilocybin\n25 mg',
            'Oral\npsilocin\n17.5 mg',
            'Sublingual\npsilocin\n2.18 mg',
            'Sublingual\npsilocin\n4.36 mg',]

        measures = \
            df_master.loc[(df_master.instrument == 'VITALS')].measure.unique().tolist() + \
            df_master.loc[(df_master.instrument == 'INDOSE')].measure.unique().tolist()

        for measure in measures:

            fig, ax = plt.subplots(figsize=[6.4, 4.8],)

            # Plot lines with all data points but no error bars
            sns.lineplot(
                data=df_master.loc[(df_master.measure == measure)],
                x='time',
                y='score',
                hue='Condition',
                style='Condition',
                palette=[
                    '#332288',
                    '#AA4477',
                    '#DDCC77',
                    '#44AA99',],
                errorbar=None,  # No error bars for the main plot
                hue_order=conditions,
                style_order=conditions)

            # Create data subset for error bars (every second time point).
            # Only plotting CIs at every second timepoint as otherwise fig is
            # too busy
            df_errorbar = df_master.loc[(df_master.measure == measure)]
            unique_times = sorted(df_errorbar['time'].unique())[1:]
            # Every second time value
            errorbar_times = [time for time in unique_times[::2]]
            df_errorbar = df_errorbar[df_errorbar['time'].isin(errorbar_times)]

            # Apply offsets to each condition
            for condition, offset in zip(conditions, errorbar_offsets):
                mask = df_errorbar['Condition'] == condition
                df_errorbar.loc[mask,
                                'time'] = df_errorbar.loc[mask,
                                                          'time'] + offset

            sns.lineplot(
                data=df_errorbar,
                x='time', y='score',
                hue='Condition',
                palette=[
                    '#332288',
                    '#AA4477',
                    '#DDCC77',
                    '#44AA99',],
                errorbar=('ci', 95),
                err_style='bars',
                err_kws=config.err_kws,
                hue_order=conditions,
                legend=False,  # Don't duplicate legend
                linestyle='None')  # No lines, just error bars

            # Labels
            ax.set_xlabel('Time [min]', fontdict=config.axislabel_fontdict)
            if measure == 'INDOSE_patInt':
                ax.set_ylabel(
                    'Participant-rated intensity',
                    fontdict=config.axislabel_fontdict)
            elif measure == 'INDOSE_facInt':
                ax.set_ylabel(
                    'Facilitator-rated intensity',
                    fontdict=config.axislabel_fontdict)
            elif measure == 'VITALS_hr':
                ax.set_ylabel(
                    'Heart rate [BPM]',
                    fontdict=config.axislabel_fontdict)
            elif measure == 'VITALS_dia':
                ax.set_ylabel(
                    'Diastolic BP [mmHg]',
                    fontdict=config.axislabel_fontdict)
            elif measure == 'VITALS_sys':
                ax.set_ylabel(
                    'Systolic BP [mmHg]',
                    fontdict=config.axislabel_fontdict)

            # Styling
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
            sns.despine(top=True, right=True, left=False, bottom=False)
            ax.yaxis.grid(True, linewidth=0.75, alpha=0.5)
            ax.xaxis.grid(False)
            ax.set_xlim([0, 300])

            if save != {}:
                commons.Plots.save_fig(
                    fig=fig,
                    save_PNG=config.save_PNG,
                    save_SVG=config.save_SVG,
                    dir_out=save['dir_out'],
                    fname_out=f'{save['fname_out_prefix']}_{measure.upper()}')

    @staticmethod
    def draw_indose_trajectory_ind(df_master, **save):
        '''
        Plots individual participant trajectories for in-dose measures over time, with each participant shown as a separate line.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame containing all measures and metadata.
            save (dict, optional): Dictionary specifying file output options. If provided, the figure will be saved to disk.
        '''

        assert isinstance(df_master, pd.DataFrame)
        measures = df_master.loc[(
            df_master.instrument == 'INDOSE')].measure.unique().tolist()

        for measure, drug_cond in itertools.product(
                measures, df_master.condition.unique()):

            if pd.isna(drug_cond):
                continue

            fig, ax = plt.subplots(figsize=[6.4, 4.8],)

            # Assign a unique color to each unique pID (up to 20 colors)
            unique_pids = df_master['pID'].unique()
            palette_colors = sns.color_palette(
                'tab20', n_colors=min(20, len(unique_pids)))
            pid_color_map = {pid: palette_colors[i % 20]
                             for i, pid in enumerate(sorted(unique_pids))}

            sns.lineplot(
                data=df_master.loc[(df_master.measure == measure) & (df_master.condition == drug_cond)],
                x='time',
                y='score',
                hue='pID',
                palette=pid_color_map,)

            # Set xy lims
            ax.set_xlim([0, 300])
            if 'INDOSE' in measure:
                ax.set_ylim([-1, 11])

            # Labels
            if measure == 'INDOSE_patInt':
                ax.set_ylabel(
                    'Intensity - patient rating',
                    fontdict=config.axislabel_fontdict)
            elif measure == 'INDOSE_facInt':
                ax.set_ylabel(
                    'Intensity - facilitator rating',
                    fontdict=config.axislabel_fontdict)
            elif measure == 'VITALS_hr':
                ax.set_ylabel(
                    'Heart rate [BPM]',
                    fontdict=config.axislabel_fontdict)
            elif measure == 'VITALS_dia':
                ax.set_ylabel(
                    'Diastolic BP [mmHg]',
                    fontdict=config.axislabel_fontdict)
            elif measure == 'VITALS_sys':
                ax.set_ylabel(
                    'Systolic BP [mmHg]',
                    fontdict=config.axislabel_fontdict)
            ax.set_xlabel('Time [mins]', fontdict=config.axislabel_fontdict)

            # Styling
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
            sns.despine(top=True, right=True, left=False, bottom=False)
            ax.yaxis.grid(True, linewidth=0.75, alpha=0.5)
            ax.xaxis.grid(False)

            if save != {}:
                commons.Plots.save_fig(
                    fig=fig,
                    save_PNG=config.save_PNG,
                    save_SVG=config.save_SVG,
                    dir_out=save['dir_out'],
                    fname_out=
                        f'{save['fname_out_prefix']}_{drug_cond}_{measure.upper()}')

    @staticmethod
    def draw_indose_AUCs_perCondition(df_indose, **save):
        '''
        Creates swarm plots of area under the curve (AUC) values for in-dose measures, comparing across conditions.

        Args:
            df_indose (pd.DataFrame): DataFrame containing in-dose metrics including AUC values.
            save (dict, optional): Dictionary specifying file output options. If provided, the figure will be saved to disk.
        '''

        assert isinstance(df_indose, pd.DataFrame)

        measures = df_indose.loc[(
            df_indose.instrument == 'INDOSE')].measure.unique().tolist()

        # Assign a unique color to each unique pID (up to 20 colors)
        unique_pids = df_indose['pID'].unique()
        palette_colors = sns.color_palette(
            'tab20', n_colors=min(20, len(unique_pids)))
        pid_color_map = {pid: palette_colors[i % 20]
                         for i, pid in enumerate(sorted(unique_pids))}

        for measure in measures:

            fig, ax = plt.subplots(figsize=[6.4, 4.8],)

            sns.swarmplot(
                data=df_indose.loc[(df_indose.measure == measure)],
                x='condition',
                y='auc',
                hue='pID',
                palette=pid_color_map)

            # Labels
            ax.set_xlabel('Condition', fontdict=config.axislabel_fontdict)
            ax.set_ylabel('AUC', fontdict=config.axislabel_fontdict)

            # Styling
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
            sns.despine(top=True, right=True, left=False, bottom=False)
            ax.yaxis.grid(True, linewidth=0.75, alpha=0.5)
            ax.xaxis.grid(False)

            if save != {}:
                commons.Plots.save_fig(
                    fig=fig,
                    save_PNG=config.save_PNG,
                    save_SVG=config.save_SVG,
                    dir_out=save['dir_out'],
                    fname_out=f'{save['fname_out_prefix']}_{measure.upper()}')

    @staticmethod
    def draw_postdose_perPID(df_master, **save):
        '''
        Creates swarm plots comparing post-dose measures between treatment conditions, with each participant shown as a separate point.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame containing all measures and metadata.
            save (dict, optional): Dictionary specifying file output options. If provided, the figure will be saved to disk.
        '''

        assert isinstance(df_master, pd.DataFrame)
        df_master = Helpers.format_conditions(df_master)

        # Assign a unique color to each unique pID (up to 20 colors)
        unique_pids = df_master['pID'].unique()
        palette_colors = sns.color_palette(
            'tab20', n_colors=min(20, len(unique_pids)))
        pid_color_map = {pid: palette_colors[i % 20]
                         for i, pid in enumerate(sorted(unique_pids))}

        for measure in df_master[(
                df_master.measure_type == 'post_dose')].measure.unique():

            fig, ax = plt.subplots(figsize=[6.4, 4.8],)

            sns.swarmplot(
                data=df_master.loc[(df_master.measure == measure)],
                x='Condition',
                y='score',
                hue='pID',
                palette=pid_color_map,
                order=[
                    'Sublingual\npsilocin\n2.18 mg',
                    'Sublingual\npsilocin\n4.36 mg',
                    'Oral\npsilocin\n17.5 mg',
                    'Oral\npsilocybin\n25 mg',], )

            # Labels
            ax.set_xlabel('')
            ax.set_ylabel(f'{measure.upper()} (normalized)',
                          fontdict=config.axislabel_fontdict)

            # Styling
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
            sns.despine(top=True, right=True, left=False, bottom=False)
            ax.yaxis.grid(True, linewidth=0.75, alpha=0.5)
            ax.xaxis.grid(False)
            ax.set_ylim([-0.05, 1.05])

            if save != {}:
                commons.Plots.save_fig(
                    fig=fig,
                    save_PNG=config.save_PNG,
                    save_SVG=config.save_SVG,
                    dir_out=save['dir_out'],
                    fname_out=f'{save['fname_out_prefix']}_{measure.upper()}')

    @staticmethod
    def draw_postdose_perCondition(df_master, **save):
        '''
        Creates boxplots with overlaid strip plots comparing post-dose measures between treatment conditions.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame containing all measures and metadata.
            save (dict, optional): Dictionary specifying file output options. If provided, figures are saved to disk.
        '''

        assert isinstance(df_master, pd.DataFrame)

        df_master = df_master.loc[df_master.condition.isin(config.conditions)]
        df_master.insert(column='x_pos', value=None, loc=df_master.shape[1])
        df_master.loc[(df_master.condition=='subl_cin_02'), 'x_pos'] = 0
        df_master.loc[(df_master.condition=='subl_cin_04'), 'x_pos'] = 1
        df_master.loc[(df_master.condition=='oral_cin_18'), 'x_pos'] = 2
        df_master.loc[(df_master.condition=='oral_bin_25'), 'x_pos'] = 3
        df_master = Helpers.format_conditions(df_master)
        boxwidth = 0.5*4/6

        for measure in df_master[(df_master.measure_type=='post_dose')].measure.unique():

            if 'TrtGuess' in measure:
                continue

            fig = plt.figure(figsize=[6.4, 4.8],)
            ax = fig.add_subplot(1, 1, 1)

            sns.boxplot(
                data = df_master.loc[(df_master.measure==measure)],
                x = 'x_pos',
                y = 'score',
                color = 'blue',
                width = boxwidth,)

            # For stripplot, color by x_pos as well
            for xpos in range(4):
                sns.stripplot(
                    data=df_master.loc[(df_master.measure==measure) & (df_master.x_pos==xpos)],
                    x = 'x_pos',
                    y = 'score',
                    color = 'blue',
                    marker = (4,1,45),)

            ### Set patch face transparency
            for patch in ax.patches:
                r, g, b, a = patch.get_facecolor()
                patch.set_facecolor((r, g, b, 0.35))

            ### Axis limits & labels
            ax.set_ylabel(f'Normalized {measure} score', fontdict=config.axislabel_fontdict)

            ### Styling & save
            sns.despine(top=True, right=True, left=True, bottom=True)
            ax.yaxis.grid(True, linewidth=0.75, alpha=0.5)
            ax.xaxis.grid(False)

            ax.set_xticks([0, 1, 2, 3])
            ax.set_xticklabels([
                'Current trial\n2.2mg\nsublingual\npsilocin',
                'Current trial\n4.4mg\nsublingual\npsilocin',
                'Current trial\n17.5mg\noral\npsilocin',
                'Current trial\n25mg\noral\npsilocybin',])
            plt.tick_params(axis='x', which='both', bottom=False, top=False)

            if save!={}:
                commons.Plots.save_fig(
                    fig = fig,
                    save_PNG = config.save_PNG,
                    save_SVG = config.save_SVG,
                    dir_out = save['dir_out'],
                    fname_out = f'{save['fname_out_prefix']}_{measure.upper()}')

    @staticmethod
    def draw_trajectory_group(df_master, **save):
        '''
        Plots aggregate treatment trajectories for the sample, showing average scores over time for each condition and measure.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame containing all measures and metadata.
            save (dict, optional): Dictionary specifying file output options. If provided, the figure will be saved to disk.
        '''

        assert isinstance(df_master, pd.DataFrame)

        df_master = df_master.loc[(df_master.measure_type == 'change') & (
            df_master.tp != 'ltfu')]
        df_master.tp.replace({
            'bsl': -5,
            'A28': 28 * 1,
            'B28': 28 * 2,
            'C28': 28 * 3,
            'D28': 28 * 4, }, inplace=True)
        df_master.tp = pd.to_numeric(df_master['tp'])

        df_master.loc[(df_master.condition == 'subl_cin_02'), 'tp'] = df_master.loc[(
            df_master.condition == 'subl_cin_02'), 'tp'] - 2
        df_master.loc[(df_master.condition == 'subl_cin_04'), 'tp'] = df_master.loc[(
            df_master.condition == 'subl_cin_04'), 'tp'] - 1
        df_master.loc[(df_master.condition == 'oral_cin_18'), 'tp'] = df_master.loc[(
            df_master.condition == 'oral_cin_18'), 'tp'] + 1
        df_master.loc[(df_master.condition == 'oral_bin_25'), 'tp'] = df_master.loc[(
            df_master.condition == 'oral_bin_25'), 'tp'] + 2
        df_master = Helpers.format_conditions(df_master)

        for measure in df_master.loc[df_master.measure_type ==
                                     'change'].measure.unique():

            # This measure only has bsl and D28, do not plot.
            if measure == 'MLC':
                continue

            fig, ax = plt.subplots(figsize=[9.6, 4.8],)

            # Do plots
            add_individual_scores = False
            if add_individual_scores:
                sns.stripplot(
                    data=df_master.loc[(df_master.measure == measure) & (df_master.tp == -5)],
                    x='tp', y='score', color='gray',
                    alpha=0.55, marker='D', legend=False)

                sns.stripplot(
                    data=df_master.loc[(df_master.measure == measure) & (df_master.tp != -5)],
                    x='tp', y='score', hue='Condition',
                    alpha=0.55, marker='D', legend=False)

            if measure != 'MLC':
                sns.lineplot(
                    data=df_master.loc[(df_master.measure == measure) & (df_master.tp == -5)],
                    x='tp', y='score', color='gray',
                    markersize=10, linewidth=0,
                    marker='o',
                    err_style='bars', err_kws=config.err_kws)

                sns.lineplot(
                    data=df_master.loc[(df_master.measure == measure) & (df_master.tp != -5)],
                    x='tp', y='score', hue='Condition',
                    markersize=10, linewidth=0,
                    marker='o',
                    err_style='bars', err_kws=config.err_kws)
            else:  # MLC only has data at D28, thus treated as special case.
                df_mlc = df_master.loc[(df_master.measure == measure)]
                df_mlc.loc[(df_mlc.tp != -5), 'tp'] = 111
                sns.lineplot(
                    data=df_mlc,
                    # df_master.loc[(df_master.measure==measure)],
                    x='tp', y='score', color='gray',
                    markersize=10, linewidth=0,
                    marker='o',
                    err_style='bars', err_kws=config.err_kws)

            # Legend
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

            # Labels
            ax.set_xlabel('Timepoint', fontdict=config.axislabel_fontdict)
            ax.set_ylabel(f'{measure.replace("_", " ")}',
                          fontdict=config.axislabel_fontdict)

            if measure == 'PHQ9':
                ax.set_ylim([0, 27])
            elif measure == 'WCS':
                ax.set_ylim([0, 1])
                ax.set_ylabel(
                    f'{measure.replace("_", " ")} (normalized)', fontdict=config.axislabel_fontdict)
            elif measure == 'ULS':
                ax.set_ylim([8, 32])
            elif measure == 'PSS':
                ax.set_ylim([0, 40])
            elif measure == 'PERMA':
                ax.set_ylim([0, 1])
                ax.set_ylabel(
                    f'{measure.replace("_", " ")} (normalized)', fontdict=config.axislabel_fontdict)

            # Styling
            plt.xticks([-5, 28 * 1, 28 * 2, 28 * 3, 28 * 4,],
                       ['bsl', 'A28', 'B28', 'C28', 'D28'])

            sns.despine(
                top=True,
                right=True,
                left=False,
                bottom=False,
                offset=5)
            ax.yaxis.grid(False)
            ax.xaxis.grid(False)

            if save != {}:
                commons.Plots.save_fig(
                    fig=fig,
                    save_PNG=config.save_PNG,
                    save_SVG=config.save_SVG,
                    dir_out=save['dir_out'],
                    fname_out=f'{save['fname_out_prefix']}_{measure.upper()}')

    @staticmethod
    def draw_trajectory_ind(df_master, **save):
        '''
        Plots individual treatment trajectories for each participant across timepoints (baseline through D28) for all change-type measures.
        Each participant is shown as a separate line with scatter points.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame containing all measures and metadata.
            save (dict, optional): Dictionary specifying file output options. If provided, figures are saved to disk.
        '''

        assert isinstance(df_master, pd.DataFrame)

        df_master = df_master.loc[(df_master.tp.isin(['bsl','A28','B28','C28','D28',]))]
        df_master['tp'] = df_master['tp'].astype(
            pd.api.types.CategoricalDtype(categories=['bsl','A28','B28','C28','D28',], ordered=True))

        for measure in df_master.loc[df_master.measure_type=='change'].measure.unique():

            df_measure = df_master.loc[(df_master.measure==measure)]
            palette = sns.color_palette("dark", n_colors=len(df_measure.pID.unique()))
            fig, ax = plt.subplots(figsize=[9.6, 4.8],)
            sns.lineplot(
                data=df_measure,
                x='tp', y='score', hue='pID',
                palette=palette,
                linewidth=1,)

            # scatterplot for single doses
            sns.scatterplot(
                data=df_measure,
                x='tp', y='score', hue='pID',
                palette=palette,
                s=70, legend=False)

            ### Legend
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

            ### Title and axis-labels
            ax.set_xlabel('Timepoints', fontdict=config.axislabel_fontdict)
            ax.set_ylabel(f'{measure.replace("_", " ")}', fontdict=config.axislabel_fontdict)

            ### Y-limits correspond to min-max of the scale  
            if measure=='PHQ9':
                ax.set_ylim([0, 27])
            elif measure=='WCS':
                ax.set_ylim([0, 1])
                ax.set_ylabel(f'{measure.replace("_", " ")} (normalized)', fontdict=config.axislabel_fontdict)
            elif measure=='ULS':
                ax.set_ylim([8, 32])
            elif measure=='PSS':
                ax.set_ylim([0, 40])
            elif measure=='PERMA':
                ax.set_ylim([0, 1])
                ax.set_ylabel(f'{measure.replace("_", " ")} (normalized)', fontdict=config.axislabel_fontdict)

            ### Styling
            sns.despine(top=True, right=True, left=False, bottom=False, offset=5)
            ax.yaxis.grid(False)
            ax.xaxis.grid(False)

            ### Save
            if save!={}:
                commons.Plots.save_fig(
                    fig = fig,
                    save_PNG = config.save_PNG,
                    save_SVG = config.save_SVG,
                    dir_out = save['dir_out'],
                    fname_out = f'{save['fname_out_prefix']}_{measure.upper()}')

    @staticmethod
    def draw_aes_swarm(df_aes_persession, **save):
        '''
        Creates a swarm plot of adverse events (AEs) per dosing session, colored by maximum AE severity.

        Args:
            df_aes_persession (pd.DataFrame): DataFrame summarizing AEs per session (rows = dose timepoints).
            save (dict, optional): Dictionary specifying file output options. If provided, the figure will be saved to disk.
        '''

        assert isinstance(df_aes_persession, pd.DataFrame)

        df_aes_persession = df_aes_persession.loc[df_aes_persession.condition != 'subl_cin_08']
        df_aes_persession = Helpers.format_conditions(df_aes_persession)
        fig, ax = plt.subplots(figsize=[9.6, 4.8],)

        swarm = sns.swarmplot(
            data=df_aes_persession,
            x='Condition',
            y='aes_n',
            size=8,
            palette=config.marlene_palette4,
            order=[
                'Sublingual\npsilocin\n2.18 mg',
                'Sublingual\npsilocin\n4.36 mg',
                'Oral\npsilocin\n17.5 mg',
                'Oral\npsilocybin\n25 mg',],
            hue='aes_maxsev')

        # Legend
        # plt.legend(title='Max severity of AEs', loc='center left', bbox_to_anchor=(1, 0.5))
        plt.legend(title='Maximum severity', loc='best')
        swarm.legend_.get_texts()[0].set_text('No adverse event')
        swarm.legend_.get_texts()[1].set_text('Mild')
        swarm.legend_.get_texts()[2].set_text('Moderate')
        swarm.legend_.get_texts()[3].set_text('Severe')

        # Labels
        plt.title(
            'Drug related adverse events',
            fontdict=config.title_fontdict)
        ax.set_xlabel('Condition', fontdict=config.axislabel_fontdict)
        ax.set_ylabel(
            'Number of adverse events',
            fontdict=config.axislabel_fontdict)
        ax.set_ylim([-0.5, df_aes_persession.aes_n.max() + 0.5])
        # plt.text(4.95, 4.5, 'Each dot is a\nsingle\ndosing session', fontsize=11, ha='center', va='bottom')

        # Styling
        plt.yticks(range(0, df_aes_persession.aes_n.max() + 1))
        # plt.yticks([0, 1, 2, 3, 4, 5, 6])
        sns.despine(top=True, right=True, left=False, bottom=False, offset=5)
        ax.yaxis.grid(False)
        ax.xaxis.grid(False)

        if save != {}:
            commons.Plots.save_fig(
                fig=fig,
                save_PNG=config.save_PNG,
                save_SVG=config.save_SVG,
                dir_out=save['dir_out'],
                fname_out=save['fname_out'])

    @staticmethod
    def draw_guess_swarm(df_master, **save):
        '''
        Plots a swarm plot of treatment guesses and confidence for patients and facilitators across conditions.

        Args:
            df_master (pd.DataFrame): Long-form master DataFrame containing treatment guess and confidence data.
            save (dict, optional): Dictionary specifying file output options. If provided, the figure will be saved to disk.
        '''

        assert isinstance(df_master, pd.DataFrame)

        for party in ['fac', 'pat']:

            df = df_master.loc[df_master.measure.isin(
                [f'TrtGuess_{party}_cond', f'TrtGuess_{party}_conf'])]
            df = df.pivot(
                index=[
                    'pID',
                    'condition'],
                columns='measure',
                values='score').reset_index()
            df = df.rename(columns={
                f'TrtGuess_{party}_cond': 'guess',
                f'TrtGuess_{party}_conf': 'conf', })

            df = df.loc[df.condition.isin(
                ['subl_cin_02', 'subl_cin_04', 'oral_cin_18', 'oral_bin_25'])]
            df['condition'] = df['condition'].astype(
                pd.api.types.CategoricalDtype(
                    categories=[
                        'subl_cin_02',
                        'subl_cin_04',
                        'oral_cin_18',
                        'oral_bin_25'],
                    ordered=True))

            df.guess = df.guess.replace({
                1: 'oral_bin_25',
                2: 'oral_cin_18',
                3: 'subl_cin_02',
                4: 'subl_cin_04',
                -1: 'oral_bin_25',
                -2: 'oral_cin_18',
                -3: 'subl_cin_04',
                -4: 'subl_cin_08', })

            df = df.loc[df.guess.isin(
                ['subl_cin_02', 'subl_cin_04', 'oral_cin_18', 'oral_bin_25'])]
            df['guess'] = df['guess'].astype(
                pd.api.types.CategoricalDtype(
                    categories=[
                        'oral_bin_25',
                        'oral_cin_18',
                        'subl_cin_04',
                        'subl_cin_02',
                    ],
                    ordered=True))

            for col in ['guess', 'condition']:
                df[col] = df[col].replace({
                    'oral_bin_25': 'Oral\npsilocybin\n25 mg',
                    'oral_cin_18': 'Oral\npsilocin\n17.5 mg',
                    'subl_cin_02': 'Sublingual\npsilocin\n2.18 mg',
                    'subl_cin_04': 'Sublingual\npsilocin\n4.36 mg',
                    'subl_cin_08': 'Sublingual\npsilocin\n8 mg', })

            fig, ax = plt.subplots(figsize=[9.6, 4.8],)

            cmap = sns.color_palette(
                "crest", as_cmap=True)  # any cmap you like
            norm = mpl.colors.Normalize(vmin=0, vmax=100)
            # import pdb; pdb.set_trace()

            sns.swarmplot(
                data=df,
                x='condition',
                y='guess',
                size=8,
                order=[
                    'Sublingual\npsilocin\n2.18 mg',
                    'Sublingual\npsilocin\n4.36 mg',
                    'Oral\npsilocin\n17.5 mg',
                    'Oral\npsilocybin\n25 mg',],
                hue='conf',
                hue_norm=norm,
            )

            # Labels
            ax.set_xlabel('Drug condition', fontdict=config.axislabel_fontdict)
            if party == 'pat':
                ax.set_ylabel(
                    "Participant guess",
                    fontdict=config.axislabel_fontdict)
            elif party == 'fac':
                ax.set_ylabel(
                    "Facilitator guess",
                    fontdict=config.axislabel_fontdict)
            else:
                assert False

            # Styling
            # plt.yticks([0, 1, 2, 3, 4, 5, 6])
            sns.despine(
                top=True,
                right=True,
                left=False,
                bottom=False,
                offset=5)
            ax.yaxis.grid(False)
            ax.xaxis.grid(False)

            if save != {}:
                commons.Plots.save_fig(
                    fig=fig,
                    save_PNG=config.save_PNG,
                    save_SVG=config.save_SVG,
                    dir_out=save['dir_out'],
                    fname_out=f'{save['fname_prefix']}_{party}')

    @staticmethod
    def draw_crosstrial_comparisons(df_master, df_psilodep2, **save):
        '''
        Creates comparative boxplots for scales that are shared between the SOAP and psilodep2 trials.
        This allows direct visual comparison of selected measures across the two studies.

        Args:
            df_master (pd.DataFrame): Long-form DataFrame of SOAP trial data.
            df_psilodep2 (pd.DataFrame): Long-form DataFrame of psilodep2 trial data.
            save (dict, optional): Dictionary specifying file output options. If provided, the figure will be saved to disk.
        '''

        df_master.insert(column='trial', value='SOAP', loc=df_master.shape[1])

        df_psilodep2.measure.replace({'MEQ_sum': 'MEQ'}, inplace=True)
        df_psilodep2.insert(
            column='trial',
            value='PDP2',
            loc=df_psilodep2.shape[1])
        df_psilodep2.insert(
            column='condition',
            value=None,
            loc=df_psilodep2.shape[1])
        df_psilodep2.loc[df_psilodep2.trt.isin(
            ['E', 'E ',]), 'condition'] = '1pdp2'
        df_psilodep2.loc[df_psilodep2.trt.isin(
            ['P', 'P ',]), 'condition'] = '25pdp2'

        shared_measures = ['MEQ', 'CEQ', 'EBI']
        df = pd.concat([df_master.loc[df_master.condition.isin(
            ['subl_cin_02', 'subl_cin_04', 'oral_cin_18', 'oral_bin_25',])], df_psilodep2])
        df = df.loc[(df.measure.isin(shared_measures))]

        df.insert(column='x_pos', value=None, loc=df.shape[1])
        df.loc[(df.condition == 'subl_cin_02'), 'x_pos'] = 0
        df.loc[(df.condition == 'subl_cin_04'), 'x_pos'] = 1
        df.loc[(df.condition == 'oral_cin_18'), 'x_pos'] = 2
        df.loc[(df.condition == 'oral_bin_25'), 'x_pos'] = 3
        df.loc[(df.condition == '1pdp2'), 'x_pos'] = 4
        df.loc[(df.condition == '25pdp2'), 'x_pos'] = 5
        boxwidth = 0.5

        for measure in shared_measures:

            fig = plt.figure(figsize=[6.4, 4.8],)
            ax = fig.add_subplot(1, 1, 1)
            plt.axvline(x=3.5, color='black', linewidth=0.75)

            sns.boxplot(
                data=df.loc[(df.measure == measure)],
                x='x_pos',
                y='score',
                showfliers=False,
                color='blue',
                width=boxwidth,)

            # For stripplot, color by x_pos as well
            for xpos in range(6):
                sns.stripplot(
                    data=df.loc[(df.measure == measure) & (df.x_pos == xpos)],
                    x='x_pos',
                    y='score',
                    color='blue',
                    marker=(4, 1, 45),)

            # Set patch face transparency
            for patch in ax.patches:
                r, g, b, a = patch.get_facecolor()
                patch.set_facecolor((r, g, b, 0.35))

            # Title
            ax.set_title(
                f"{measure.upper()} cross-trial comparison",
                fontdict={
                    'fontsize': 16,
                    'fontweight': 'bold'})

            # Axis labels
            ax.set_ylabel(
                f'Normalized {measure} score',
                fontdict=config.axislabel_fontdict)
            ax.set_xlabel(None)
            ax.set_ylim([-0.05, 1])

            ax.set_xticklabels([
                'Current trial\n2.2mg\nsublingual\npsilocin',
                'Current trial\n4.4mg\nsublingual\npsilocin',
                'Current trial\n17.5mg\noral\npsilocin',
                'Current trial\n25mg\noral\npsilocybin',
                'Psilodep2\n1mg\noral\npsilocybin',
                'Psilodep2\n25mg\noral\npsilocybin'])
            plt.tick_params(axis='x', which='both', bottom=False, top=False)

            # Styling
            sns.despine(
                top=True,
                right=True,
                left=False,
                bottom=True,
                offset=5)
            ax.yaxis.grid(True, linewidth=0.75, alpha=0.5)
            ax.xaxis.grid(False)

            if save != {}:
                commons.Plots.save_fig(
                    fig=fig,
                    dir_out=save['dir_out'],
                    fname_out=f'{save['fname_prefix']}_{measure}',
                    save_PNG=config.save_PNG,
                    save_SVG=config.save_SVG)


class Helpers():
    ''' Auxiliary functions '''

    @staticmethod
    def format_conditions(df):
        '''
        Converts the 'condition' column in the input DataFrame to more readable labels for plotting.

        Args:
            df (pd.DataFrame): DataFrame with a 'condition' column containing coded condition names.

        Returns:
            df (pd.DataFrame): same as input with a new 'Condition' column containing formatted, human-readable labels.
        '''

        assert isinstance(df, pd.DataFrame)

        df = df.rename(columns={'condition': 'Condition'})
        df = df.replace({
            'oral_bin_25': 'Oral\npsilocybin\n25 mg',
            'oral_cin_18': 'Oral\npsilocin\n17.5 mg',
            'subl_cin_02': 'Sublingual\npsilocin\n2.18 mg',
            'subl_cin_04': 'Sublingual\npsilocin\n4.36 mg',
            'subl_cin_08': 'Sublingual\npsilocin\n8 mg', })

        return df

    @staticmethod
    def clean_df_redcap(df_redcap, rm_spurious_tps=True):
        '''
        Cleans and standardizes a raw REDCap export DataFrame by renaming columns, mapping event names to timepoints, and removing test or spurious rows.

        Args:
            df_redcap (pd.DataFrame): Raw REDCap export DataFrame.
            rm_spurious_tps (bool, optional): Whether to remove timepoints without measures. Defaults to True.

        Returns:
            df_redcap (pd.DataFrame): Cleaned REDCap DataFrame with standardized columns and timepoints.
        '''

        # rename columns
        df_redcap = df_redcap.rename(columns={
            'participant_id': 'pID',
            'redcap_event_name': 'tp',
            'redcap_repeat_instance': 'repeat'})

        # rename timepoints
        df_redcap['tp'] = df_redcap['tp'].replace({
            # 'phone_screen_arm_1',
            # 'participant_status_arm_1',
            'visit_1_screen_vis_arm_1': 'bsl',
            # 'visit_2_neuro_visi_arm_1',
            # 'visit_4_inperson_p_arm_1',
            'a00_dosing_session_arm_1': 'A0',
            'a01_integration_se_arm_1': 'A1',
            'a28_followup_arm_1': 'A28',
            # 'b_prep_visit_arm_1',
            'b00_dosing_session_arm_1': 'B0',
            'b01_integration_se_arm_1': 'B1',
            'b28_followup_arm_1': 'B28',
            # 'c_prep_visit_arm_1',
            'c00_dosing_session_arm_1': 'C0',
            'c01_integration_se_arm_1': 'C1',
            'c28_followup_arm_1': 'C28',
            # 'd_prep_visit_arm_1',
            'd00_dosing_session_arm_1': 'D0',
            'd01_integration_se_arm_1': 'D1',
            'd28_followup_arm_1': 'D28',
            # 'followup_mri_arm_1',
            '6month_followup_arm_1': 'ltfu',
            # 'visit_3_prep_visit_arm_1',
            # 'unscheduled_visit_arm_1'
        },)

        # This participant's D28 was mislabelled by accident, fixing here
        #   CRC discussed with: Cesar Molina
        df_redcap.loc[(df_redcap.pID == '1224') & (
            df_redcap.tp == 'unscheduled_visit_arm_1'), 'tp'] = 'D28'

        # Remove timepoints without measures
        if rm_spurious_tps:
            df_redcap = df_redcap.loc[df_redcap.tp.isin([
                'bsl',
                'A0', 'A1', 'A28',
                'B0', 'B1', 'B28',
                'C0', 'C1', 'C28',
                'D0', 'D1', 'D28',
                'ltfu',])]

        # remove test rows & convert pID to numeric
        df_redcap = df_redcap[~df_redcap['pID'].str.contains(
            'test', case=False)]
        df_redcap = df_redcap[~df_redcap['pID'].str.contains(
            'participant expressed feeling', case=False)]
        df_redcap.pID = pd.to_numeric(df_redcap['pID'])

        return df_redcap

    @staticmethod
    def preprocess_psychist_scores(df_redcap):
        '''
        Converts textbox (string) responses in psychedelic history columns to numeric values and corrects known typos in column names.

        Args:
            df_redcap (pd.DataFrame): REDCap export DataFrame containing psychedelic history columns.

        Returns:
            df_redcap (pd.DataFrame): DataFrame with updated psychedelic history columns as numeric values where applicable.
        '''

        # correct typo
        df_redcap.rename(columns={'ph_ibogane': 'ph_ibogaine'}, inplace=True)

        cols_psychist = [
            'ph_lsd',
            'ph_psilocybin',
            'ph_ketamine',
            'ph_dmt',
            'ph_ibogaine',
            'ph_mdma',
            'ph_mda',
            'ph_mescaline',
            'ph_2cx',
            'ph_4acodmt',
            'ph_5meodmt',]

        for col in cols_psychist:  # convert text responses to numbers
            df_redcap.loc[(df_redcap.psychedelic_history_complete == 2) & (
                df_redcap[col] == 0), f'{col}3'] = 0

        return df_redcap

    @staticmethod
    def preprocess_trtguess(df_redcap):
        '''
        Processes blinding assessment columns in the REDCap DataFrame, renaming columns and updating values for completed assessments and protocol changes.

        Args:
            df_redcap (pd.DataFrame): Raw REDCap export DataFrame.

        Returns:
            df_redcap (pd.DataFrame): DataFrame with processed blinding assessment columns.
        '''

        assert isinstance(df_redcap, pd.DataFrame)

        df_redcap.loc[(df_redcap.blinding_assessment_274350_complete == 2), 'blinding_pat_dose'] = - \
            df_redcap.loc[(df_redcap.blinding_assessment_274350_complete == 2)].blinding_pat_dosepost
        df_redcap.loc[(df_redcap.blinding_assessment_274350_complete == 2), 'blinding_pat_conf'] = df_redcap.loc[(
            df_redcap.blinding_assessment_274350_complete == 2)].blinding_pat_conf_post
        df_redcap.loc[(df_redcap.blinding_assessment_274350_complete == 2), 'blinding_assessment_complete'] = df_redcap.loc[(
            df_redcap.blinding_assessment_274350_complete == 2)].blinding_assessment_274350_complete

        df_redcap.loc[(df_redcap.facilitator_blinding_assessment_5a4115_complete == 2), 'blinding_fac_dose'] = - \
            df_redcap.loc[(df_redcap.facilitator_blinding_assessment_5a4115_complete == 2)].blinding_fac_dosepost
        df_redcap.loc[(df_redcap.facilitator_blinding_assessment_5a4115_complete == 2), 'blinding_fac_conf'] = df_redcap.loc[(
            df_redcap.facilitator_blinding_assessment_5a4115_complete == 2)].blinding_fac_conf_post
        df_redcap.loc[(df_redcap.facilitator_blinding_assessment_5a4115_complete == 2), 'facilitator_blinding_assessment_complete'] = df_redcap.loc[(
            df_redcap.facilitator_blinding_assessment_5a4115_complete == 2)].facilitator_blinding_assessment_5a4115_complete

        return df_redcap
