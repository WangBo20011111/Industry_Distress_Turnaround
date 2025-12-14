from Functions import *
from IndustryFactor_PB import *
import warnings
warnings.filterwarnings('ignore')

data_path = '/data/data'


def load_finance_report(year, type, statement_type, fields=[]):
    with data_api.Client() as client:
        df = client.get_factor_data(
            factor_name = type,
            date_range = pd.date_range(start=str(year) + '0331', end=str(year) + '1231', inclusive='both')
        )
    df = df[df['statement_type'] == statement_type]
    df = df.rename(columns={'announce_date': 'trading_day'})
    df = df[['trading_day', 'security_id', 'report_period'] + fields]
    return df


def main_load_finance_report(from_year, to_year, type, statement_type, fields=[]):
    with ProcessPoolExecutor(40) as pool:
        futures = list(
            pool.submit(load_finance_report, year, type, statement_type, fields)
            for year in range(from_year, to_year + 1)
        )
        results = []
        for f in tqdm(as_completed(futures), total=len(futures), desc='获取报表数据'):
            r = f.result()
            if r is not None:
                results.append(r)
    
    report = pd.concat(results, axis=0).sort_values(by=['trading_day', 'security_id'])
    return report


def insert_yoy_growth(df, date_col, factor_cols=[]):
    for fac in factor_cols:
        factor = df.pivot(index=date_col, columns='security_id', values=fac).sort_index()
        d1 = factor.index.min()
        d2 = factor.index.max()
        quarter_ends = pd.date_range(d1, d2, freq='Q').strftime('%Y%m%d')
        factor = factor.reindex(quarter_ends).sort_index()
        factor = factor.ffill()
        fac_yoy = factor / factor.shift(4) - 1
        fac_yoy = fac_yoy.stack().reset_index()
        fac_yoy.columns = [date_col, 'security_id', fac+'_yoy_growth']

        df = df.merge(fac_yoy, on=[date_col, 'security_id'], how='left')
    return df


def insert_yoy_average(df, date_col, factor_cols):
    for fac in factor_cols:
        factor = df.pivot(index=date_col, columns='security_id', values=fac).sort_index()
        d1 = factor.index.min()
        d2 = factor.index.max()
        quarter_ends = pd.date_range(d1, d2, freq='Q').strftime('%Y%m%d')
        factor = factor.reindex(quarter_ends).sort_index()
        factor = factor.ffill()

        factor_ends = factor.loc[factor.index.str[4:6] == '12']
        factor_ends = factor_ends.reindex(quarter_ends).sort_index().ffill()
        factor_ends.loc[factor_ends.index.str[4:6] == '12'] = np.nan
        factor_ends = factor_ends.ffill()

        factor_yoy = (factor + factor_ends) / 2
        factor_yoy = factor_yoy.stack().reset_index()
        factor_yoy.columns = [date_col, 'security_id', fac+'_yoy_average']

        df = df.merge(factor_yoy, how='left', on=['security_id', date_col])
    return df


def fill_nan(df, date_col, factor_cols):
    for fac in factor_cols:
        factor = df.pivot(index=date_col, columns='security_id', values=fac).sort_index()
        d1 = factor.index.min()
        d2 = factor.index.max()
        quarter_ends = pd.date_range(d1, d2, freq='Q').strftime('%Y%m%d')
        factor = factor.reindex(quarter_ends).sort_index()
        factor = factor.ffill()
        factor = factor.stack().reset_index()
        factor.columns = [date_col, 'security_id', fac+'_ffill']

        df = df.merge(factor, on=[date_col, 'security_id'], how='left')
    return df


def security_inventory_pressure(from_year, to_year):
    balance = main_load_finance_report(from_year, to_year, 'balance_sheet', '408001000', ['inventories', 'fix_assets', 'intang_assets', 'totak_assets'])
    income = main_load_finance_report(from_year, to_year, 'income', '408001000', ['less_operating_cost'])
    income_single = main_load_finance_report(from_year, to_year, 'income', '408002000', ['operating_revenue'])
    cash = main_load_finance_report(from_year, to_year, 'cash_flow', '408001000', ['cash_recp_borrow', 'proc_issue_bonds'])
    cash_single = main_load_finance_report(from_year, to_year, 'cash_flow', '408002000', ['cash_pay_acq_const_fiolta', 'depr_fa_coga_dpba', 'amort_intang_assets'])

    df = balance.merge(income, on=['report_period', 'security_id'], how='left')
    df = df.merge(income_single[['report_period', 'security_id', 'operating_revenue']], on=['report_period', 'security_id'], how='left')
    df = df.merge(cash, on=['report_period', 'security_id'], how='left')
    df = df.merge(cash_single[['report_period', 'security_id', 'cash_pay_acq_const_fiolta', 'depr_fa_coga_dpba', 'amort_intang_assets']], on=['report_period', 'security_id'], how='left')

    df = insert_yoy_growth(df, date_col='report_period', factor_cols=['inventories'])
    df = insert_yoy_average(df, date_col='report_period', factor_cols=['fix_assets', 'total_assets', 'inventories'])

    df['inventory_turnover'] = df['less_operating_cost'] / df['inventories_yoy_average']
    df['capital_expenditure'] = df['cash_pay_acq_const_fiolta'] / df['operating_revenue']
    df['capital_financing'] = (df['cash_recp_borrow'] + df['proc_issue_bonds']) / df['assets_yoy_average']

    df = df.replace('None', pd.NA).dropna(subset=['trading_day'])
    df['trading_day'] = transform_trade_day(df['security_id'].values, df['trading_day'].values)
    df = df.replace('None', pd.NA).dropna(subset=['trading_day'])

    df = df.sort_values(by=['security_id', 'trading_day', 'report_period'])
    df = df.drop_duplicates(subset=['trading_day', 'security_id'], keep='last')

    stocks = df['security_id'].unique()
    d1 = df['trading_day'].min()
    d2 = df['trading_day'].max()
    calendar = get_calendar(d1, d2)
    full_index = pd.MultiIndex.from_product(
        [stocks, calendar['trading_day']],
        names = ['security_id', 'trading_day']
    )
    df = df.set_index(['security_id', 'trading_day']).reindex(full_index).reset_index()
    df = df.sort_values(by=['security_id', 'trading_day'])
    df = df.groupby('security_id', as_index=False).apply(lambda x: x.ffill())

    return df[[
        'trading_day', 'security_id', 'inventories_yoy_growth',
        'inventory_turnover',  'capital_expenditure', 'capital_financing'
    ]]


def industry_inventory_pressure(factor_stocks, from_year, to_year):
    with ProcessPoolExecutor(40) as pool:
        futures = list(pool.submit(load_industry_kinds, year, "上海申银万国证券研究有限公司") for year in range(from_year, to_year) + 1)
        results = list(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='获取行业成分数据'))
    ind = pd.concat(results, axis=0)
    dates = ind[['industry_name', 'trading_day']].drop_duplicates().sort_values(['industry_name', 'trading_day'])
    prev_var = ind[['industry_name', 'trading_day', 'security_id']].rename(columns={'trading_day': 'prev_date'})
    dates['prev_date'] = dates.groupby('industry_name')['trading_day'].shift(1)
    tmp = dates.merge(prev_var, on=['industry_name', 'prev_date'], how='left')
    ind = tmp[['trading_day', 'industry_name', 'security_id']].sort_values(by=['trading_day', 'industry_name']).dropna()

    with ProcessPoolExecutor(40) as pool:
        futures = list(pool.submit(load_market_capitalization, year) for year in range(from_year, to_year + 1))
        results = list(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='获取市值数据'))
    component_mv = pd.concat(results, axis=0)
    component_mv = component_mv.sort_values(by=['trading_day', 'security_id'])

    with ProcessPoolExecutor(40) as pool:
        futures = list(pool.submit(load_ret, year) for year in range(from_year, to_year + 1))
        results = list(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='获取收益数据'))
    ret = pd.concat(results, axis=0)
    ret = ret.sort_values(by=['trading_day', 'security_id'])

    df = ind.merge(component_mv, on=['trading_day', 'security_id'], how='left')
    df = df.merge(factor_stocks, on['trading_day', 'security_id'], how='left')
    df = df.merge(ret, on=['trading_day', 'security_id'], how='left')
    df = df.replace([np.inf, -np.inf], np.nan)

    df['mv_toatal'] = df.groupby(['trading_day', 'industry_name'])['market_capitalization'].transform('sum')
    df['weight'] = df['market_capitalization'] / df['mv_total']

    df['inventories_weighted'] = df['inventories_yoy_growth'] * df['weight']
    df['inventory_turnover_weighted'] = df['inventory_turnover'] * df['weight']
    df['capital_expenditure_weighted'] = df['capital_expenditure'] * df['weight']
    df['capital_financing_weighted'] = df['capital_financing'] * df['weight']

    ind_info = df.copy(deep=True).sort_values(by=['trading_day', 'industry_name', 'market_capitaliztion'])
    ind_info['inventories_ind'] = ind_info.groupby(['trading_day', 'industry_name'])['inventories_weighted'].transform('sum')
    ind_info['inventory_turnover_ind'] = ind_info.groupby(['trading_day'], 'industry_name')['inventory_turnover_weighted'].transform('sum')
    ind_info['capital_expenditure_ind'] = ind_info.groupby(['trading_day'], 'industry_name')['capital_expenditure_weighted'].transform('sum')
    ind_info['capital_financing_ind'] = ind_info.groupby(['trading_day'], 'industry_name')['capital_financing_weighted'].transform('sum')

    ind_info = ind_info.drop_duplicates(subset=['trading_day', 'industry_name'], keep='first')
    return ind_info[['trading_day', 'industry_name', 'inventories_ind', 'inventory_turnover_ind', 'capital_expenditure_ind', 'capital_financing_ind']]


if __name__ == '__main__':
    stocks_pressure = security_inventory_pressure(2009, 2025)
    ind_info = industry_inventory_pressure(stocks_pressure, 2009, 2025)
    ind_info.to_parquet(f'{data_path}/factor/IndInventoryPressure.parquet')
    print(ind_info)