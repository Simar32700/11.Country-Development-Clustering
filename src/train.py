"""Reproducible country clustering; run from any working directory."""
from pathlib import Path
import hashlib
import json
import platform
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.cluster.hierarchy import linkage, dendrogram, cut_tree, is_monotonic
from sklearn.cluster import AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['gdpp', 'income', 'life_expec', 'child_mort', 'inflation', 'health']
METHODS = ['single', 'complete', 'average', 'centroid', 'ward']


def clean_data(raw):
    df = raw.copy()
    df.columns = df.columns.str.strip()
    required = ['country'] + FEATURES
    if not set(required).issubset(df.columns):
        raise ValueError('Required columns: ' + ', '.join(required))
    before = len(df)
    df = df[required].drop_duplicates().copy()
    duplicates = before - len(df)
    if df.country.isna().any():
        raise ValueError('Missing country identifier')
    df['country'] = df.country.astype(str).str.strip()
    if df.country.eq('').any() or df.country.duplicated().any():
        raise ValueError('Blank or conflicting country identifiers')
    invalid = {}
    for c in FEATURES:
        values = pd.to_numeric(df[c], errors='coerce')
        bad = ~np.isfinite(values)
        if c != 'inflation':
            bad |= values < 0
        if c == 'life_expec':
            bad |= (values <= 0) | (values > 120)
        if c == 'child_mort':
            bad |= values > 1000
        if c == 'health':
            bad |= values > 100
        invalid[c] = int(bad.sum())
        df[c] = values.mask(bad)
    if df[FEATURES].isna().all().any():
        raise ValueError('Entirely missing feature')
    if len(df) < 12:
        raise ValueError('At least 12 countries are required')
    return df.sort_values('country').reset_index(drop=True), {
        'raw_rows': before, 'clean_rows': len(df), 'duplicates_removed': duplicates,
        'missing_or_invalid_values': invalid,
        'policy': 'Median imputation; retain outliers and negative inflation; alphabetical row order.'}


def labels_for(tree, k):
    # Cut by merge count: produces exactly k groups even with tied heights/inversions.
    return cut_tree(tree, n_clusters=[k]).ravel()


def main():
    result = ROOT / 'results'
    figures = result / 'figures'
    for folder in [figures, ROOT / 'models', ROOT / 'data/processed']:
        folder.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'data/raw/Country-data.csv'
    df, audit = clean_data(pd.read_csv(source))
    audit['sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    audit['source'] = 'https://raw.githubusercontent.com/Trilochan-Mahapatra/Datasets/main/Country-data.csv'
    (result / 'data_quality.json').write_text(json.dumps(audit, indent=2))
    df.to_csv(ROOT / 'data/processed/countries_clean.csv', index=False)
    preprocessor = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    z = preprocessor.fit_transform(df[FEATURES])
    rows, trees = [], {}
    for method in METHODS:
        tree = linkage(z, method=method, metric='euclidean')
        trees[method] = tree
        np.save(result / f'linkage_{method}.npy', tree)
        for k in range(2, min(10, len(df)-1) + 1):
            labels = labels_for(tree, k)
            counts = np.bincount(labels)
            rows.append(dict(linkage=method, k=k, silhouette=silhouette_score(z, labels),
                             davies_bouldin=davies_bouldin_score(z, labels),
                             calinski_harabasz=calinski_harabasz_score(z, labels),
                             smallest_cluster=int(counts.min()), monotonic=bool(is_monotonic(tree))))
        plt.figure(figsize=(12, 6))
        dendrogram(tree, truncate_mode='lastp', p=25, show_leaf_counts=True)
        plt.title(f'{method.title()} linkage: final 25 branches (parentheses = country counts)')
        plt.ylabel('Merge height (method-specific standardized distance)')
        plt.xlabel('Leaf index or contracted branch')
        plt.tight_layout()
        plt.savefig(figures / f'dendrogram_{method}.png', dpi=160)
        plt.close()
    comparison = pd.DataFrame(rows)
    comparison.to_csv(result / 'linkage_k_comparison.csv', index=False)
    # Guard against choosing a seemingly strong score driven by tiny outlier groups.
    eligible = comparison[(comparison.linkage == 'ward') & (comparison.smallest_cluster >= 5)]
    if eligible.empty:
        raise ValueError('No Ward candidate has at least five countries per cluster; inspect comparison.')
    best = eligible.sort_values(['silhouette', 'k'], ascending=[False, True]).iloc[0]
    k = int(best.k)
    model = AgglomerativeClustering(n_clusters=k, linkage='ward', compute_distances=True)
    labels = model.fit_predict(z)
    agreement = adjusted_rand_score(labels, labels_for(trees['ward'], k))
    if agreement < 1 - 1e-12:
        raise RuntimeError('SciPy and sklearn Ward partitions disagree')
    df['cluster'] = labels
    df.to_csv(result / 'country_clusters.csv', index=False)
    profiles = df.groupby('cluster')[FEATURES].mean()
    profiles.insert(0, 'countries', df.groupby('cluster').size())
    profiles.to_csv(result / 'cluster_profiles.csv')
    joblib.dump({'preprocessor': preprocessor, 'model': model, 'features': FEATURES,
                 'countries': df.country.tolist(), 'labels': labels}, ROOT / 'models/country_clustering.joblib')
    plt.figure(figsize=(9, 5))
    for method in METHODS:
        sub = comparison[comparison.linkage == method]
        plt.plot(sub.k, sub.silhouette, marker='o', label=method)
    plt.xlabel('Number of clusters'); plt.ylabel('Silhouette score'); plt.legend()
    plt.tight_layout(); plt.savefig(figures / 'cluster_selection.png', dpi=160); plt.close()
    pca = PCA(n_components=2)
    xy = pca.fit_transform(z)
    plt.figure(figsize=(10, 7))
    for group in sorted(set(labels)):
        mask = labels == group
        plt.scatter(xy[mask, 0], xy[mask, 1], label=f'Cluster {group} (n={mask.sum()})', alpha=.8)
    for i in np.argsort(np.linalg.norm(xy, axis=1))[-10:]:
        plt.annotate(df.country.iloc[i], xy[i], fontsize=7)
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    plt.title('Country clusters: PCA visualization of six standardized features')
    plt.legend(); plt.tight_layout(); plt.savefig(figures / 'country_clusters_pca.png', dpi=160); plt.close()
    means = pd.DataFrame(z, columns=FEATURES).groupby(labels).mean()
    plt.figure(figsize=(10, 4))
    plt.imshow(means, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
    plt.xticks(range(6), FEATURES); plt.yticks(range(k), [f'Cluster {i}' for i in range(k)])
    plt.colorbar(label='Mean standardized feature'); plt.tight_layout()
    plt.savefig(figures / 'cluster_profile_heatmap.png', dpi=160); plt.close()
    # Full labeled tree is useful for finding individual countries.
    plt.figure(figsize=(15, 30))
    dendrogram(trees['ward'], labels=df.country.tolist(), orientation='right', leaf_font_size=6)
    plt.xlabel('Ward merge height'); plt.tight_layout()
    plt.savefig(figures / 'ward_all_countries.png', dpi=150); plt.close()
    metrics = {'countries': len(df), 'selected_linkage': 'ward', 'selected_k': k,
               'selection': 'Highest Ward silhouette over k=2..10 with minimum cluster size 5; smaller k wins ties.',
               'silhouette': float(best.silhouette), 'davies_bouldin': float(best.davies_bouldin),
               'calinski_harabasz': float(best.calinski_harabasz), 'scipy_sklearn_ari': agreement,
               'python': platform.python_version(), 'sklearn': sklearn.__version__, 'scipy': scipy.__version__}
    (result / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    report = f'# Project 11 results\n\n{len(df)} countries; Ward linkage; **{k} clusters**.\n\nSilhouette: {best.silhouette:.4f}; Davies-Bouldin: {best.davies_bouldin:.4f}; Calinski-Harabasz: {best.calinski_harabasz:.2f}.\n\nThese are descriptive internal metrics on the fitted sample, not accuracy or independent validation.\n\n'
    for group, frame in df.groupby('cluster'):
        report += f'## Cluster {group}: {len(frame)} countries\n\n' + ', '.join(frame.country) + '\n\n'
    report += 'See cluster_profiles.csv for means in original units and linkage_k_comparison.csv for all candidate scores. Cluster numbers are arbitrary; these are not official development classifications.\n'
    (result / 'RESULTS.md').write_text(report, encoding='utf-8')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
