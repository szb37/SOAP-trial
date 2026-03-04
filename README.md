Hello,

This repo contains code and output for the Sublingual vs. Oral Psilocin (SOAP) trial!
More info about the trial: https://clinicaltrials.gov/study/NCT05317689.
At this point we do not share data publicaly, if you would like to collaborate please reach out.
We are in the process of publishing results, will update this readme with link to the publications when they are out. 

Notes:
- Codebase works in tandem with the [szb_commons repo](https://github.com/szb37/szb_commons/tree/9832228a18b5ab06d858b30bf95266d3df951526). Make sure you get the repo at the commit the link points to, backwards compatibility is not guaranteed. Once you have the repo on disk, change *path_szb_commons* in *src/config.py* to point to its location on your system.
- It is expected that you run the analysis from the conda environment (=conda_env.yml) included in this repo.
- analysis.ipynb walks you through every stats /tables / figure in the main apper. 
- All outputs are stored in the 'exports SOAP' folder.