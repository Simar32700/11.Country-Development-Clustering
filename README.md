# Mini Project 11: Country Development Clustering

Group countries by six socioeconomic indicators using **unsupervised agglomerative hierarchical clustering**. This project includes the dataset, reproducible Python code, a notebook, five linkage comparisons, dendrograms, country assignments, cluster profiles, and a saved model.

## Run

Open a terminal in this folder with Python 3.10 or newer:

```powershell
python -m pip install -r requirements.txt
python src/train.py
python -m unittest discover -s tests -v
```

Training works offline with the included snapshot. It replaces generated outputs. Open `project_walkthrough.ipynb` in Jupyter or VS Code for the guided version (install Jupyter separately if needed).

## Dataset

The Country Socioeconomic Dataset contains 167 countries. The snapshot was downloaded on 2026-12-30 from this [public CSV mirror](https://github.com/Trilochan-Mahapatra/Datasets/blob/main/Country-data.csv). The commonly circulated dataset is associated with [HELP International country clustering](https://www.kaggle.com/datasets/rohan0301/unsupervised-learning-on-country-data). This mirror does not establish observation years, collection methods, or reuse rights. Treat it as historical teaching data, not current country statistics. `results/data_quality.json` records the source and exact SHA-256 checksum.

| Input | CSV column | Interpretation |
|---|---|---|
| GDP per capita | gdpp | GDP divided by population, source dollar units |
| Income per person | income | Net income per person, source dollar units |
| Life expectancy | life_expec | Years at birth |
| Child mortality | child_mort | Deaths under age five per 1,000 live births |
| Inflation | inflation | Source inflation indicator, percent; definition and reference period are poorly documented |
| Healthcare expenditure | health | Health spending as a percentage of GDP; not dollars per person |

Country names identify records and never enter distance calculations. Other available columns (exports, imports, fertility) are deliberately excluded to match the six requested inputs. A high health spending share does not itself establish better healthcare or greater absolute spending.

## Workflow

1. Validate identifiers and six numerical columns, remove exact duplicates, reject conflicting country names, and flag missing/invalid values. Keep negative inflation and legitimate outliers.
2. Median-impute numerical values, then standardize each feature to zero mean and unit variance. Fit on all countries because this is a descriptive partition of the supplied sample, with no prediction holdout claim.
3. Build Euclidean hierarchies for single, complete, average, centroid, and Ward linkage. Save every merge tree.
4. Cut each hierarchy at exactly 2 through 10 clusters and compare silhouette, Davies-Bouldin, Calinski-Harabasz, and smallest cluster size.
5. Select the highest silhouette **among Ward candidates with at least five countries per cluster**; smaller k wins ties. Five is an explicit teaching heuristic that discourages singleton-driven selections, not a statistical guarantee. Inspect the comparison and dendrograms before accepting the partition. If no candidate qualifies, the script stops for review.
6. Fit scikit-learn's AgglomerativeClustering and verify its partition matches the SciPy Ward cut using adjusted Rand index. Save country assignments, original-unit means, figures, preprocessing and model metadata.

Scaling matters: unscaled dollars would dominate years and percentages. Standardization still leaves sensitivity to outliers. Income and GDP are correlated, as are mortality and life expectancy, so these dimensions can receive extra implicit weight. Compare robust scaling or log-transformed positive monetary features as a separate sensitivity experiment; the baseline uses raw standardized values for transparency. There is no initialization seed because hierarchical merging is deterministic for fixed input order; tied distances can still depend on ordering or implementation.

## New concepts

**Agglomerative clustering** starts with one cluster per country and repeatedly merges the closest pair. The merges cannot be undone. **Divisive clustering** starts with all countries together and recursively splits them; it is a different top-down family and is explained here, not implemented by AgglomerativeClustering.

A **dendrogram** shows merge order and merge heights. Countries at the leaves join into larger branches; height describes the method's merge criterion, not time. For a monotonic tree, a horizontal cut gives the groups below it. A large gap between consecutive merge heights can suggest a cut, but does not establish an objectively correct number of clusters. The truncated trees show the final 25 branches, while `ward_all_countries.png` labels every country.

| Linkage | How it measures cluster separation | Behavior |
|---|---|---|
| Single | Minimum pairwise distance between members of two clusters | Can discover elongated groups; prone to chaining |
| Complete | Maximum pairwise distance | Encourages compact groups; sensitive to extremes |
| Average | Mean distance across all cross-cluster pairs | Compromise between single and complete |
| Centroid | Euclidean distance between cluster means | Can have inversions: later merges at lower heights |
| Ward | Chooses the merge with smallest increase in within-cluster sum of squares | Often compact groups; use Euclidean geometry |

Centroid linkage uses SciPy because scikit-learn's AgglomerativeClustering does not support it. SciPy's Ward height is `sqrt(2 * increase in SSE)`, not the raw SSE increase. Merge heights are method-specific and should not be compared as equivalent quantities across methods. Centroid inversions make ordinary horizontal cutting harder to interpret; the code cuts by merge count to obtain exactly k groups, including tied heights. Monotonicity is recorded in the comparison CSV.

**Choosing k:** silhouette is higher when groups are cohesive and separated; Davies-Bouldin is better when lower, and Calinski-Harabasz when higher. Use these together with cluster sizes, dendrogram gaps, profiles, and the purpose of the analysis. An impressive silhouette can come from isolating outliers. All reported scores use the fitted countries and selected representation; selecting k using them makes them descriptive, not independent validation.

## Outputs

- `results/RESULTS.md`: selected k, numerical metrics, and country lists.
- `results/country_clusters.csv`: every country, all six indicators, and its cluster ID.
- `results/cluster_profiles.csv`: country counts and feature means in original units.
- `results/linkage_k_comparison.csv`: all five methods and nine candidate cuts each.
- `results/figures/`: five truncated dendrograms, full Ward dendrogram, selection chart, PCA scatter, and standardized profile heatmap.
- `results/linkage_*.npy`: full SciPy merge matrices.
- `results/metrics.json`, `results/data_quality.json`: model diagnostics, environment, cleaning, and provenance.
- `models/country_clustering.joblib`: fitted preprocessing, agglomerative model, input columns, country order, and labels. Load only trusted joblib files and use compatible dependency versions; `requirements-observed.txt` captures the bundled run.
- `data/processed/countries_clean.csv`: cleaned six-feature dataset.

PCA is used only to draw a two-dimensional view; clustering uses all six standardized indicators. Overlap in the plot does not imply identical six-dimensional profiles.

## Interpretation and limitations

Cluster IDs are arbitrary and are not official development categories or a ranking. Read all six feature means before naming any group. Country-level averages hide inequality and regional differences. These clusters do not identify causes, predict future development, or justify aid decisions on their own.

There are no ground-truth cluster labels, so accuracy, precision, recall, F1, ROC AUC, and confusion matrices are inapplicable. Hierarchical clustering has **no native predict method**: adding a country can change the entire hierarchy. To include new countries, validate their indicators and rerun the analysis jointly; the saved artifact preserves this fitted partition rather than promising out-of-sample prediction. A nearest-centroid assignment would be a separate approximation and is not implemented here.

Classical hierarchical clustering needs roughly quadratic distance storage, so this small country dataset is appropriate; very large datasets require a different scalability strategy.
