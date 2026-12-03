import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import sys, os
REPO = sys.argv[1] if len(sys.argv) > 1 else '.'
T = os.path.join(REPO, '(Output Pengolahan) swap_outputs_FULL', 'tables') + os.sep
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figs') + os.sep
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8.5,
                     'axes.titlesize': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'axes.linewidth': 0.6})
CA, CB = '#2B6CB0', '#C05621'
DS = ['P-GBO', 'P-CO', 'P-PMO', 'B-oil', 'B-coffee', 'B-juice']

# ---------------- Fig: mean spectra (stacked) ----------------
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mean_spectra.json')))
fig, ax = plt.subplots(figsize=(3.5, 2.35))
for i, k in enumerate(DS):
    wn = np.array(d[k]['wn']); m = np.array(d[k]['mean']); ok = np.isfinite(m)
    wn, m = wn[ok], m[ok]; m = (m - m.min()) / (m.max() - m.min())
    off = (len(DS) - 1 - i) * 1.05
    ax.plot(wn, m + off, color=CA if k.startswith('P') else CB, lw=0.7)
    ax.text(4120, off + 0.12, k, ha='right', va='bottom', fontsize=7.5, color=CA if k.startswith('P') else CB)
ax.axvspan(2280, 2400, color='0.75', alpha=0.45, lw=0)
ax.text(2340, 6.45, 'CO$_2$\n2400–2280', ha='center', va='bottom', fontsize=6.8, color='0.25')
ax.axvspan(600, 1800, color='#E8F0E0', alpha=0.6, lw=0, zorder=0)
ax.text(1200, 6.45, 'fingerprint\n1800–600', ha='center', va='bottom', fontsize=6.8, color='0.3')
ax.set_xlim(4150, 480); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_ylim(-0.1, 7.1)
ax.set_xlabel('Wavenumber (cm$^{-1}$)')
fig.savefig(O + 'spectra.pdf'); plt.close(fig)

# ---------------- Fig: detection heatmaps ----------------
s = pd.read_csv(T + 'T02_summary_detection.csv')
models = ['A:LR', 'A:kNN', 'A:RF', 'A:GB', 'B:PLS', 'B:SVR', 'B:RF', 'B:MLP', 'B:CNN', 'B:KAN']
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.55))
for ax, met, lab in zip(axs, ['F1', 'MCC'], ['(a) F1', '(b) MCC']):
    M = s.pivot(index='Model', columns='Dataset', values=met + '_mean').loc[models, DS].values
    SD = s.pivot(index='Model', columns='Dataset', values=met + '_sd').loc[models, DS].values
    vmin = 0.85 if met == 'F1' else 0.45
    im = ax.imshow(M, cmap='YlGn', vmin=vmin, vmax=1.0, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.3f}', ha='center', va='center', fontsize=6.6,
                    color='white' if M[i, j] > vmin + 0.8 * (1 - vmin) else 'black')
    for j in range(M.shape[1]):
        for fam, rows in (('A', range(0, 4)), ('B', range(4, 10))):
            r = list(rows); i = r[int(np.argmax(M[r, j]))]
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=CA if fam == 'A' else CB, lw=1.3))
    ax.axhline(3.5, color='k', lw=0.8)
    ax.set_xticks(range(6)); ax.set_xticklabels(DS, rotation=0, fontsize=7)
    ax.set_yticks(range(10)); ax.set_yticklabels(models, fontsize=7.2)
    for t in ax.get_yticklabels():
        t.set_color(CA if t.get_text().startswith('A') else CB)
    ax.set_title(lab + ' (mean over 10 outer folds)', fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=6.5)
    for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout(w_pad=1.0)
fig.savefig(O + 'heatmap.pdf'); plt.close(fig)

# ---------------- Fig: R3 + R4 ----------------
r3 = pd.read_csv(T + 'T13_R3_leave_low_level_out.csv')
r4 = pd.read_csv(T + 'T14_R4_domain_shift.csv')
fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.75))
ax = axs[0]; x = np.arange(6); w = 0.38
for k, (fam, c) in enumerate((('A', CA), ('B', CB))):
    sub = r3[r3.Famili == fam].set_index('Dataset').loc[DS]
    ax.bar(x + (k - 0.5) * w, sub['Recall_low mean'], w, yerr=sub['Recall_low std'], color=c, label=f'Framework {fam}',
           error_kw=dict(lw=0.6, capsize=1.5))
    for xi, v, e in zip(x + (k - 0.5) * w, sub['Recall_low mean'], sub['Recall_low std']):
        ax.text(xi, v + e + 0.03, f'{v:.2f}', ha='center', va='bottom', fontsize=5.6, rotation=90)
ax.set_xticks(x); ax.set_xticklabels([f'{a}\n({b})' for a, b in zip(DS, ['0.5–2%', '0.5–2%', '0.5–2%', '3–6%', '5–10%', '5–10%'])], fontsize=6.8)
ax.set_ylim(0, 1.38); ax.set_ylabel('Recall on unseen\nlowest levels')
ax.set_title('(a) R3: lowest levels removed from training', fontsize=8.5)
fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.55, 1.035), fontsize=7.2, handlelength=1.2)
ax = axs[1]
p = r4[r4.Dataset.str.startswith('P')].copy()
p['scen'] = p.Dataset.str.replace('P-', '') + '→' + p.Held_out.str.replace('uji pada campuran P-', '')
sc = list(dict.fromkeys(p.scen))
x = np.arange(len(sc))
for k, (fam, c) in enumerate((('A', CA), ('B', CB))):
    v = p[p.Famili == fam].set_index('scen').loc[sc, 'Recall'].values
    ax.bar(x + (k - 0.5) * w, v, w, color=c)
    for xi, vv in zip(x + (k - 0.5) * w, v):
        ax.text(xi, vv + 0.03, f'{vv:.2f}', ha='center', va='bottom', fontsize=5.6, rotation=90)
ax.set_xticks(x); ax.set_xticklabels([t.replace('→', '\n→') for t in sc], fontsize=6.8)
ax.set_ylim(0, 1.3); ax.set_ylabel('Recall on mixtures\nwith unseen adulterant')
ax.set_xlabel('Training adulterant → test adulterant (patchouli datasets)')
ax.set_title('(b) R4: transfer to an unseen adulterant', fontsize=8.5)
fig.tight_layout(h_pad=0.8)
fig.savefig(O + 'r3r4.pdf'); plt.close(fig)

# ---------------- Fig: compute cost ----------------
f = pd.read_csv(T + 'T01_fold_metrics.csv')
order = f.groupby('Model').Time_s.median().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(3.5, 2.75))
for i, m in enumerate(order):
    v = f[f.Model == m].Time_s.values
    fam = f[f.Model == m].Family.iloc[0]
    c = CA if fam == 'A' else (CB if fam == 'B' else '#6B9BD1')
    ax.boxplot(v, positions=[i], vert=False, widths=0.6, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=c, alpha=0.35, color=c, lw=0.6), medianprops=dict(color=c, lw=1.2),
               whiskerprops=dict(color=c, lw=0.6), capprops=dict(color=c, lw=0.6))
    jit = (np.random.RandomState(0).rand(len(v)) - 0.5) * 0.35
    ax.scatter(v, i + jit, s=2.5, color=c, alpha=0.6, lw=0)
    ax.text(v.max() * 1.25, i, f'{np.median(v):.1f} s', va='center', fontsize=6.6)
ax.set_xscale('log'); ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=7.2)
for t in ax.get_yticklabels():
    tx = t.get_text(); t.set_color(CA if tx.startswith('A:') else (CB if tx.startswith('B:') else '#4A7DB8'))
ax.set_xlabel('Wall-clock time per outer fold, including tuning (s, log scale)')
ax.set_xlim(0.05, 6000)
fig.savefig(O + 'cost.pdf'); plt.close(fig)

# ---------------- Fig: interpretability ----------------
sh = pd.read_csv(T + 'T19_SHAP_top15.csv'); sh = sh[sh.Dataset == 'P-GBO'].sort_values('mean_abs_SHAP')
oc = pd.read_csv(T + 'T18_occlusion.csv')
fig = plt.figure(figsize=(3.5, 3.55))
ax = fig.add_axes([0.2, 0.60, 0.76, 0.36])
inco2 = (sh.Wavenumber >= 2280) & (sh.Wavenumber <= 2400)
ax.barh(range(len(sh)), sh.mean_abs_SHAP, color=np.where(inco2, '#8A8A8A', CA))
ax.set_yticks(range(len(sh))); ax.set_yticklabels([f'{w:.0f}' for w in sh.Wavenumber], fontsize=6.4)
ax.set_xlabel('mean |SHAP| (A:GB, P-GBO)'); ax.set_ylabel('cm$^{-1}$')
ax.set_title('(a) Top-15 wavenumbers; grey = CO$_2$ band (11 of 15)', fontsize=8.2)
ax2 = fig.add_axes([0.30, 0.07, 0.62, 0.38])
regs = [r for r in oc.Region.unique() if r != 'Tanpa oklusi']
cols = [(ds, fam) for ds in ['P-GBO', 'P-CO', 'P-PMO'] for fam in ('A', 'B')]
M = np.array([[oc[(oc.Dataset == ds) & (oc.Famili == fam) & (oc.Region == r)].dF1.values[0] for (ds, fam) in cols] for r in regs])
im = ax2.imshow(M, cmap='Oranges', vmin=0, vmax=0.22, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax2.text(j, i, f'{M[i, j]:.3f}', ha='center', va='center', fontsize=6, color='white' if M[i, j] > 0.15 else 'black')
ax2.set_xticks(range(len(cols))); ax2.set_xticklabels([f'{ds}\n{fam}' for ds, fam in cols], fontsize=6.4)
ax2.set_yticks(range(len(regs))); ax2.set_yticklabels([r.replace('C=C/H2O', 'C=C/H$_2$O').replace('CO2', 'CO$_2$') for r in regs], fontsize=6.4)
ax2.set_title('(b) Drop in F1 when a band is occluded at test time', fontsize=8.2)
for sp in ax2.spines.values(): sp.set_visible(False)
fig.savefig(O + 'interp.pdf'); plt.close(fig)
print('figures done')
