import pandas as pd
import numpy as np
import warnings
import data_api
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import datetime
from typing import Literal

data_path = '/data/data/'

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)



def load_industry_kinds(year, source: Literal["上海申银万国证券研究所有限公司", "中信证券股份有限公司"]):
    with data_api.Client() as client:
        df = client.get_factor_data(
            factor_name = 'industry_members',
            date_range = pd.date_range(start=str(year) + '0101', end=str(year) + '1231', inclusive='both'),
            security_id = [source]
        )
    df = df[
        df['industry_level'] == 2
    ]
    df = df[['trading_day', 'industry_name', 'security_id']].sort_values(by=['trading_day', 'industry_name'])
    return df


def load_Index(year, Index_id='000985.SH'):
    with data_api.Client() as client:
        df = client.get_factor_data(
            factor_name = 'index_members',
            date_range = pd.date_range(start=str(year) + '0101', end=str(year) + '1231', inclusive='both'),
            security_id = [Index_id]
        )[['trading_day', 'security_id']]
    return df


def load_pd(year):
    with data_api.Client() as client:
        df = client.get_factor_data(
            factor_name = 'eod_derivative_indicator',
            date_range = pd.date_range(start=str(year) + '0101', end=str(year) + '1231', inclusive='both')
        )[['trading_day', 'security_id', 'price_book']]
    return df


def load_market_capitalization(year):
    with data_api.Client() as client:
        df = client.get_factor_data(
            factor_name = 'eod_derivative_indicator',
            date_range = pd.date_range(start=str(year) + '0101', end=str(year) + '1231', inclusive='both'),
        )[['trading_day', 'security_id', 'market_capitalization']]
    return df


def load_ret(year):
    with data_api.Client() as client:
        df = client.get_factor_data(
            factor_name = 'eod_prices',
            date_range = pd.date_range(start=str(year) + '0101', end=str(year) + '1231', inclusive='both'),
        )[['trading_day', 'security_id', 'open_price']]
    df = df.sort_values(by=['security_id', 'trading_day'])
    df['ret'] = df.groupby('security_id')['open_price'].pct_change()
    return df[['trading_day', 'security_id', 'ret']].dropna()


def cal_industry_data(from_year, to_year):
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
        futures = list(pool.submit(load_pd, year) for year in range(from_year, to_year + 1))
        results = list(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='获取PB数据'))
    component_pb = pd.concat(results, axis=0)
    component_pb = component_pb.sort_values(by=['trading_day', 'security_id'])

    with ProcessPoolExecutor(40) as pool:
        futures = list(pool.submit(load_ret, year) for year in range(from_year, to_year + 1))
        results = list(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='获取收益数据'))
    ret = pd.concat(results, axis=0)
    ret = ret.sort_values(by=['trading_day', 'security_id'])

    df = ind.merge(component_pb, on=['trading_day', 'security_id'], how='left')
    df = df.merge(component_mv, on['trading_day', 'security_id'], how='left')
    df = df.merge(ret, on=['trading_day', 'security_id'], how='left')
    df = df.dropna().sort_values(by=['trading_day', 'industry_name', 'market_capitalization'])

    df['mv_toatal'] = df.groupby(['trading_day', 'industry_name'])['market_capitalization'].transform('sum')
    df['weight'] = df['market_capitalization'] / df['mv_total']
    df['pb_weighted'] = df['price_book'] * df['weight']
    df['ret_weighted'] = df['ret'] * df['weight']

    ind_info = df.copy(deep=True).sort_values(by=['trading_day', 'industry_name', 'market_capitaliztion'])
    ind_info['PB_ind'] = ind_info.groupby(['trading_day', 'industry_name'])['pb_weighted'].transform('sum')
    ind_info['ret_ind'] = ind_info.groupby(['trading_day'], 'industry_name')['ret_weighted'].transform('sum')

    cols = []
    for i in tqdm(np.arange(0.1, 1.1, 0.1), desc='获取不同分位数的收益'):
        split = ind_info.groupby(['trading_day', 'industry_name'], as_index=False).apply(lambda x: x.iloc[-int(np.floor(len(x) * i)):, :])
        split['mv_total'] = split.groupby(['trading_day', 'industry_name'])['market_capitalization'].transform("sum")
        split['wieght'] = split['market_capitalization'] / split['mv_total']
        split['ret_weighted'] = split['ret'] * split['weight']
        ret_sum = split.groupby(['trading_day', 'industry_name'])['ret_weighted'].sum().rename(f'ret{int(i*100)}%_ind')
        cols.append(ret_sum)
    cols = pd.concat(cols, axis=1)
    ind_info = ind_info.drop_duplicates(subset=['trading_day', 'industry_name'], keep='first')
    ind_info = ind_info.merge(cols, on=['trading_day', 'industry_name'], how='left')
    ind_info = ind_info.drop(columns=['mv_total', 'market_capitalization', 'weight', 'pb_weighted', 'ret_weighted'])
    return ind_info


def cal_industry_st_data(from_year, to_year):
    with ProcessPoolExecutor(40) as pool:
        futures = list(pool.submit(load_industry_kinds, year, "上海申银万国证券研究所有限公司") for year in range(from_year, to_year + 1))
        results = list(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='获取行业成分数据'))
    ind = pd.concat(results, axis=0)
    dates = ind[['industry_name', 'trading_day']].drop_duplicates().sort_values(['industry_name', 'trading_day'])


def cal_Index_data(from_year, to_year):
    with ProcessPoolExecutor(40) as pool:
        futures = list(pool.submit(load_Index, year, '000985.SH') for year in range(from_year, to_year + 1))
        results = list(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='获取综指成分数据'))
    ind = pd.concat(results, axis=0)

    with ProcessPoolExecutor(40) as pool:
        futures = list(pool.submit(load_pb, year) for year in range(from_year, to_year + 1))
        results = list(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='获取PB数据'))
    component_pb = pd.concat(results, axis=0)
    component_pb = component_pb.sort_values(by=['trading_day', 'security_id'])

    with ProcessPoolExecutor(40) as pool:
        futures = list(pool.submit(load_ret, year) for year in range(from_year, to_year + 1))
        results = list(f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='获取收益数据'))
    ret = pd.concat(results, axis=0)
    ret = ret.sort_values(by=['trading_day', 'security_id'])

    df = ind.merge(component_pb, on=['trading_day', 'security_id'], how='left')
    df = df.merge(ret, on=['trading_day', 'security_id'], how='left')

    df = df.dropna(subset=['price_book'])
    df['mv_total'] = df.groupby(['trading_day'])['market_capitalization'].trasform('sum')
    df['weight'] = df['market_capitalization'] / df['mv_total']
    df['pb_weighted'] = df['price_book'] * df['weight']
    df['ret_weighted'] = df['ret'] * df['weight']

    df['PB_Index'] = df.groupby(['trading_day'])['pb_weighted'].transform('sum')
    df = df.drop_duplicates(subset=['trading_day'], keep='first')
    return df[['trading_day', 'PB_Index']]


if __name__ == '__main__':
    today = datetime.datetime.today().strftime('%Y%m%d')

    PB_ind = cal_industry_data(2009, 2025)
    PB_ind.to_parquet(f'{data_path}/basic/ind_info.parquet')
    print(PB_ind.tail())


