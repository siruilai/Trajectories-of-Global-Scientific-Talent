import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import wbgapi as wb

# 1. 从你的完整矩阵图中提取的 27 个国家/地区 × 15 个时间窗口 Centrality 数据[cite: 24]
windows = [1983, 1986, 1989, 1992, 1995, 1998, 2001, 2004, 2007, 2010, 2013, 2016, 2019, 2022, 2025]

centrality_data = {
    'US': [0.2702, 0.2687, 0.2596, 0.2353, 0.2158, 0.1966, 0.1998, 0.1747, 0.1551, 0.1438, 0.1442, 0.1432, 0.1323, 0.1266, 0.1426],
    'GB': [0.1131, 0.1235, 0.1223, 0.1253, 0.1271, 0.1307, 0.1210, 0.1165, 0.1175, 0.1021, 0.1013, 0.0997, 0.0893, 0.0826, 0.0802],
    'DE': [0.0457, 0.0463, 0.0429, 0.0451, 0.0465, 0.0488, 0.0530, 0.0540, 0.0502, 0.0538, 0.0550, 0.0518, 0.0564, 0.0635, 0.0597],
    'FR': [0.0481, 0.0470, 0.0484, 0.0533, 0.0506, 0.0480, 0.0474, 0.0486, 0.0454, 0.0444, 0.0393, 0.0363, 0.0360, 0.0357, 0.0355],
    'CA': [0.0671, 0.0482, 0.0555, 0.0527, 0.0331, 0.0334, 0.0382, 0.0400, 0.0351, 0.0314, 0.0297, 0.0283, 0.0304, 0.0291, 0.0300],
    'AU': [0.0314, 0.0309, 0.0300, 0.0328, 0.0345, 0.0321, 0.0322, 0.0345, 0.0378, 0.0376, 0.0374, 0.0341, 0.0334, 0.0227, 0.0296],
    'IT': [0.0221, 0.0248, 0.0266, 0.0299, 0.0237, 0.0225, 0.0282, 0.0252, 0.0253, 0.0225, 0.0218, 0.0221, 0.0252, 0.0304, 0.0322],
    'CH': [0.0216, 0.0242, 0.0230, 0.0246, 0.0218, 0.0211, 0.0234, 0.0241, 0.0234, 0.0258, 0.0252, 0.0248, 0.0268, 0.0317, 0.0309],
    'BR': [0.0194, 0.0200, 0.0207, 0.0191, 0.0280, 0.0268, 0.0196, 0.0200, 0.0185, 0.0228, 0.0241, 0.0279, 0.0261, 0.0185, 0.0218],
    'JP': [0.0184, 0.0173, 0.0209, 0.0210, 0.0252, 0.0237, 0.0241, 0.0242, 0.0217, 0.0202, 0.0182, 0.0189, 0.0189, 0.0170, 0.0176],
    'ES': [0.0148, 0.0219, 0.0242, 0.0302, 0.0355, 0.0379, 0.0421, 0.0480, 0.0517, 0.0507, 0.0381, 0.0417, 0.0463, 0.0488, 0.0476],
    'NL': [0.0129, 0.0122, 0.0133, 0.0160, 0.0178, 0.0207, 0.0219, 0.0209, 0.0216, 0.0224, 0.0212, 0.0220, 0.0252, 0.0281, 0.0257],
    'KR': [0.0061, 0.0097, 0.0136, 0.0184, 0.0233, 0.0155, 0.0131, 0.0158, 0.0145, 0.0143, 0.0160, 0.0140, 0.0128, 0.0142, 0.0127],
    'SE': [0.0144, 0.0083, 0.0126, 0.0116, 0.0136, 0.0172, 0.0148, 0.0144, 0.0159, 0.0188, 0.0180, 0.0173, 0.0182, 0.0180, 0.0173],
    'PT': [0.0134, 0.0108, 0.0119, 0.0134, 0.0135, 0.0148, 0.0164, 0.0173, 0.0172, 0.0214, 0.0170, 0.0179, 0.0185, 0.0156, 0.0148],
    'MX': [0.0181, 0.0193, 0.0140, 0.0130, 0.0157, 0.0142, 0.0159, 0.0133, 0.0124, 0.0116, 0.0099, 0.0116, 0.0110, 0.0103, 0.0094],
    'CN': [0.0042, 0.0049, 0.0061, 0.0052, 0.0101, 0.0088, 0.0111, 0.0162, 0.0201, 0.0276, 0.0362, 0.0451, 0.0534, 0.0585, 0.0525],
    'IN': [0.0084, 0.0098, 0.0098, 0.0078, 0.0064, 0.0084, 0.0083, 0.0090, 0.0127, 0.0164, 0.0191, 0.0171, 0.0169, 0.0185, 0.0204],
    'BE': [0.0092, 0.0099, 0.0107, 0.0108, 0.0111, 0.0121, 0.0118, 0.0121, 0.0119, 0.0135, 0.0143, 0.0139, 0.0163, 0.0196, 0.0178],
    'CO': [0.0036, 0.0081, 0.0061, 0.0056, 0.0083, 0.0081, 0.0083, 0.0092, 0.0101, 0.0118, 0.0114, 0.0142, 0.0131, 0.0111, 0.0108],
    'MY': [0.0050, 0.0081, 0.0090, 0.0075, 0.0077, 0.0127, 0.0116, 0.0094, 0.0111, 0.0117, 0.0124, 0.0096, 0.0074, 0.0074, 0.0063],
    'TR': [0.0060, 0.0083, 0.0060, 0.0085, 0.0122, 0.0088, 0.0098, 0.0096, 0.0095, 0.0093, 0.0121, 0.0121, 0.0116, 0.0099, 0.0083],
    'SA': [0.0054, 0.0052, 0.0050, 0.0036, 0.0032, 0.0037, 0.0043, 0.0048, 0.0062, 0.0108, 0.0136, 0.0101, 0.0079, 0.0066, 0.0074],
    'DK': [0.0053, 0.0046, 0.0072, 0.0066, 0.0081, 0.0086, 0.0084, 0.0084, 0.0094, 0.0107, 0.0118, 0.0118, 0.0123, 0.0136, 0.0139],
    'AT': [0.0054, 0.0035, 0.0056, 0.0058, 0.0076, 0.0082, 0.0084, 0.0087, 0.0101, 0.0106, 0.0110, 0.0102, 0.0116, 0.0147, 0.0140],
    'IE': [0.0048, 0.0051, 0.0046, 0.0089, 0.0074, 0.0092, 0.0097, 0.0110, 0.0110, 0.0086, 0.0074, 0.0088, 0.0097, 0.0104, 0.0117],
    'HK': [0.0018, 0.0026, 0.0029, 0.0047, 0.0064, 0.0061, 0.0039, 0.0040, 0.0060, 0.0055, 0.0063, 0.0073, 0.0073, 0.0096, 0.0142]
}

# ISO-2 转 ISO-3 映射（World Bank API 使用 ISO-3）
iso2_to_iso3 = {
    'US':'USA', 'GB':'GBR', 'DE':'DEU', 'FR':'FRA', 'CA':'CAN', 'AU':'AUS', 'IT':'ITA', 'CH':'CHE',
    'BR':'BRA', 'JP':'JPN', 'ES':'ESP', 'NL':'NLD', 'KR':'KOR', 'SE':'SWE', 'PT':'PRT', 'MX':'MEX',
    'CN':'CHN', 'IN':'IND', 'BE':'BEL', 'CO':'COL', 'MY':'MYS', 'TR':'TUR', 'SA':'SAU', 'DK':'DNK',
    'AT':'AUT', 'IE':'IRL', 'HK':'HKG'
}

# 展开为长面板格式 (Country-Window Panel)
rows = []
for c2, vals in centrality_data.items():
    for w, c_score in zip(windows, vals):
        rows.append({'iso2': c2, 'iso3': iso2_to_iso3[c2], 'window': w, 'centrality': c_score})
df_panel = pd.DataFrame(rows)

# 2. 自动从 World Bank 拉取 1981-2024 宏观外部变量并按 3 年窗口取均值
indicators = {
    'GB.XPD.RSDV.GD.ZS': 'rd_gdp',       # R&D 支出占 GDP 比重 (%)
    'SP.POP.SCIE.RD.P6': 'researchers',  # 每百万人口研究人员数
    'NY.GDP.PCAP.KD': 'gdp_pc',          # 人均 GDP (2015 不变价美元)
    'PV.EST': 'pol_stab'                 # WGI 政治稳定与无暴力指数
}

wb_raw = wb.data.DataFrame(list(indicators.keys()), economy=list(iso2_to_iso3.values()), time=range(1981, 2025))
wb_raw = wb_raw.reset_index().rename(columns={'economy': 'iso3', 'series': 'indicator'})

# 整理为三年窗口均值（解决单年数据缺失，并与 Centrality 窗口严格对齐）
wb_long = wb_raw.melt(id_vars=['iso3', 'indicator'], var_name='yr_str', value_name='val')
wb_long['year'] = wb_long['yr_str'].str.replace('YR', '').astype(int)
wb_long['indicator'] = wb_long['indicator'].map(indicators)

# 将每一年映射到对应的 3 年滑窗结束年 (1981-1983 -> 1983, ..., 2023-2024 -> 2025)
def map_window(y):
    for w in windows:
        if w - 2 <= y <= w:
            return w
    return np.nan

wb_long['window'] = wb_long['year'].apply(map_window)
wb_win = wb_long.dropna(subset=['window']).groupby(['iso3', 'window', 'indicator'])['val'].mean().unstack().reset_index()

# 合并面板数据
df = pd.merge(df_panel, wb_win, on=['iso3', 'window'], how='left')
df['log_centrality'] = np.log(df['centrality'])
df['log_gdp_pc'] = np.log(df['gdp_pc'])
df['log_researchers'] = np.log(df['researchers'])

# 3. 估计 4 个递进的双向固定效应面板模型 (Country FE + Time Window FE, 国家层面聚类稳健标准误)
m1 = smf.ols('log_centrality ~ rd_gdp + C(iso3) + C(window)', data=df.dropna(subset=['rd_gdp'])).fit(
    cov_type='cluster', cov_kwds={'groups': df.dropna(subset=['rd_gdp'])['iso3']}
)
m2 = smf.ols('log_centrality ~ log_researchers + C(iso3) + C(window)', data=df.dropna(subset=['log_researchers'])).fit(
    cov_type='cluster', cov_kwds={'groups': df.dropna(subset=['log_researchers'])['iso3']}
)
m3 = smf.ols('log_centrality ~ pol_stab + C(iso3) + C(window)', data=df.dropna(subset=['pol_stab'])).fit(
    cov_type='cluster', cov_kwds={'groups': df.dropna(subset=['pol_stab'])['iso3']}
)
m4 = smf.ols('log_centrality ~ rd_gdp + pol_stab + log_gdp_pc + C(iso3) + C(window)', 
             data=df.dropna(subset=['rd_gdp', 'pol_stab', 'log_gdp_pc'])).fit(
    cov_type='cluster', cov_kwds={'groups': df.dropna(subset=['rd_gdp', 'pol_stab', 'log_gdp_pc'])['iso3']}
)

for idx, m in enumerate([m1, m2, m3, m4], 1):
    print(f"\n=== Model ({idx}) | N = {int(m.nobs)} | R2 = {m.rsquared:.4f} ===")
    for var in ['rd_gdp', 'log_researchers', 'pol_stab', 'log_gdp_pc']:
        if var in m.params:
            print(f"{var:18s}: coef = {m.params[var]:8.4f}, se = {m.bse[var]:8.4f}, p = {m.pvalues[var]:6.4f}")
