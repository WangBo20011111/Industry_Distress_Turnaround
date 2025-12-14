from Functions import *
from IndustryFactor_PB import *
from functools import reduce


data_path = '/data/data'
graph_path = '/data/graph'


def factor_adjust(df, Index, smooth=None):
    if smooth is not None:
        df = df.rolling(smooth, min_period=smooth).mean()
    
    Index = Index.reindex(df.index)
    nan = Index[::-1].notna().cumsum() == 0
    nan = nan[::-1]
    Index = Index.ffill().mask(nan)
    df = df.div(Index.iloc[:, 0], axis=0)
    return df


def index_completion(df, d1=None, d2=None):
    if d1 is None:
        d1 = df.index.min()
    if d2 is None:
        d2 = df.index.max()
    
    calendar = get_calendar(d1, d2)
    df = df.reindex(calendar['trading_day']).sort_index()
    nan = (df[::-1].notna().cumsum() == 0)[::-1]
    df = df.ffill().mask(nan)
    return df


def standard_zscore(df, method='section', times_window=252):
    factor = df.copy(deep=True)
    if method == 'section':
        mean = factor.mean(axis=1)
        std = factor.std(axis=1)
        zscore = (factor.sub(mean, axis=0)).div(std, axis=0)
    
    elif method == 'times':
        if times_window is None:
            print('未设置时间序列标准化窗口')
            exit(-1)
        mean = factor.rolling(times_window, min_period=times_window).mean().shift(1)
        std = factor.rolling(times_window, min_period=times_window).std(ddof=0).shift(1)
        zscore = (factor - mean) / std
    return zscore


def rank_cross_section(df, ascending=True):
    df = df.rank(axis=1, method='min', ascending=ascending).astype("Int64")
    return df


def conditions_PB(df, id_col, ascendings:dict, standard_method:dict, main_factor='PB_ind', other_factors=[], smooth=30, number=0.1, times_window=250):
    conditions = []
    factor = pd.pivot(df, index='trading_day', columns=id_col, values=main_factor).sort_index()
    factor = index_completion(factor)
    factor = factor_adjust(factor, Index=Index_info, smooth=smooth).shift(1)
    main_zscore = standard_zscore(factor, method=standard_method[main_factor], times_window=times_window)
    main_rank = rank_cross_section(main_zscore, ascending=ascendings[main_factor])
    up_limit = main_rank.notna().sum(axis=1) * number
    conditions.append(main_rank.le(up_limit, axis=0).fillna(False).astype(int))

    mean = main_zscore.rolling(252).mean()
    std = main_zscore.rolling(252).std()
    min = main_zscore.rolling(252).min()
    distress = ((min < mean - 1 * std) & (main_zscore > (mean - 1 * std))).astype(int)
    conditions.append(distress)

    if len(other_factors):
        for fac in other_factors:
            factor = pd.pivot(df, index='trading_day', columns=id_col, values=fac).sort_index()
            factor = index_completion(factor).shift(1)
            factor = factor.reindex(main_zscore.index)
            if fac == 'roe_chg':
                conditions.append((factor > 0).fillna(False).astype(int))

            zscore = standard_zscore(factor, method=standard_method[fac], times_window=times_window)
            rank = rank_cross_section(zscore, ascending=ascendings[fac])
            up_limit = rank.notna().sum(axis=1) * 2 / 3
            conditions.append(rank.le(up_limit, axis=0).fillna(False).astype(int))
        
    portfolio = reduce(lambda a, b: a & b, conditions)
    portfolio = index_completion(portfolio).fillna(0)
    return portfolio
