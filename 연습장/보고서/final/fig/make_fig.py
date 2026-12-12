"""보고서 5장·4.5절 그림: final 결과(ic_monthly.csv, explain_shap.csv, 드라이브 final_processed)로 다시 그림.
사용: python fig/make_fig.py <ic_monthly.csv> <explain_shap.csv>"""
import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1]); d = d[d.period == 'test'].copy(); d['tm'] = pd.PeriodIndex(d.month, freq='M') + 1
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for u, c, l in [('all', '#1f5fa8', 'All stocks'), ('top200', '#c0504d', 'Top 200 (news universe)')]:
    g = d[d.universe == u].sort_values('tm'); x = g.tm.dt.to_timestamp()
    ax[0].plot(x, g.ic.cumsum(), color=c, label=l, lw=2)
    if u == 'all':
        ax[1].bar(x, g.ic, width=20, color=np.where(g.ic > 0, '#1f5fa8', '#c0504d'))
        ax[1].axhline(g.ic.mean(), color='k', ls='--', lw=1)
ax[0].set_title('Cumulative monthly IC (target month 2022-01 ~ 2025-12)', fontsize=9); ax[0].legend(fontsize=8, frameon=False)
ax[1].set_title('Monthly IC, all stocks (dashed = mean)', fontsize=9)
for a in ax: a.grid(alpha=.3); a.tick_params(labelsize=8); a.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig('fig/ic_test.png', dpi=200)
s = pd.read_csv(sys.argv[2]); s = s[s.mean_abs_shap > 1e-4][::-1]
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.barh(s['var'], s.mean_abs_shap, color=['#1f5fa8' if x > 0 else '#c0504d' for x in s.direction])
ax.set_xlabel('mean |SHAP| (return-rank units); blue = higher value -> higher next-month rank, red = lower', fontsize=7.5)
ax.tick_params(labelsize=8); ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig('fig/explain_shap.png', dpi=200)
