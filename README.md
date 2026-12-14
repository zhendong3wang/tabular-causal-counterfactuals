# CausalCACTUS: A Causally Consistent and Context-aware Framework for Counterfactual Explanations
Official implementation of: **"CausalCACTUS: A Causally Consistent and Context-aware Framework for Counterfactual Explanations"**, published in the *Machine Learning (MACH)* journal. <br/>
[[paper_link]](https://doi.org/10.1007/s10994-026-07155-2)

If you find this GitHub repo useful in your research work, please consider citing our paper:
```
@article{wang_causalcactus_2026,
	title = {{CausalCACTUS}: {A} {Causally} {Consistent} and {Context}-{Aware} {Framework} for {Counterfactual} {Explanations}},
	volume = {115},
	issn = {1573-0565},
	url = {https://doi.org/10.1007/s10994-026-07155-2},
	doi = {10.1007/s10994-026-07155-2},
	number = {10},
	journal = {Machine Learning},
	author = {Wang, Zhendong and García, Diego and Enguita, José M. and Chatterjee, Saikat and Jansson, Magnus},
	month = sep,
	year = {2026},
	pages = {233},
}
``` 

## Requirements
All experiments are evaluated on a Tesla V100 DGXS 32GB GPU and an Intel(R) Xeon(R) CPU E5-2698 40-Core Processor, with following dependencies:
- Python version: 3.9 (key libraries can be found in `requirements.txt`)
- Cuda version: 11.2 

### Installation
```
pip install -r requirements.txt
```

## Reproducing Results
Step-by-step commands to reproduce the results:
1. Causal graph learning scripts can be found in the [`notebooks_rex`](./notebooks_rex/) folder. The supplied DOT priors in [`configs/causal_graphs_rex/`](configs/causal_graphs_rex/).

2. Train auto-encoder (AE) and classififer model artifacts for experiments. The scripts save model artifacts under [`configs/models/`](configs/models/).
```
bash trainAEs.sh

bash trainClassifiers.sh
```

3. Evaluation for running the main benchmark.

```
bash run_main_test.sh
```

4. Ablation study for the alpha and the component ablation.

```
bash run_ablation_test1.sh

bash run_ablation_test2.sh
```

5. Result files are available in the [`results`](./results/) folder. Evaluation appends to existing CSVs. Use a fresh output path for an independent run. See [experiment configurations](configs/experiments/), [reference results](results/), and [evaluation and analysis notebooks](notebooks_causal_cactus/).


## Example code to run for a single dataset
1. Run results for one dataset and one prior (e.g., this command evaluates the Credit dataset with the minimum prior):

```
python cf_evaluate_main.py --dataset credit --prior min --output results_credit.csv
```

2. Example of how to run for each model scripts are available in the [`notebooks_causal_cactus`](./notebooks_causal_cactus/) folder. The notebook for scripts can be found in the [`notebooks_causal_cactus`](./notebooks_causal_cactus/) folder.

## Data
All the datasets are publicly available tabular datasets across different application domains, listed in the [`data`](./data) folder.
Three of these datasets focus on credit approval prediction (where the prediction target is a binary credit risk or loan outcome label): 
1. Give Me Credit (**Credit**)
2. German Credit (**German**)
3. Home Equity Line of Credit (**HELOC**)


Additionally, we considered two datasets from other domains: 

4. **Adult** income dataset (with the prediction target as income levels)

5. **Law** education dataset(where the outcome is bar passage for law school students).

These datasets range in sample size from 462 to 16,668 instances and include varying numbers of features (both categorical and numerical), which demonstrate the generalizability of our experiments.
