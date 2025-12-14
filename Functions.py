import pandas as pd
import numpy as np
import data_api
import matplotlib
from tqdm import tqdm
import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import seaborn as sns

matplotlib.use('agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/code/msyh.ttc')

plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.set_option('display.width', None)
plt.set_option('display.max_columns', None)
plt.rcParams['axes.unicode_minus'] = False

data_path = '/data/data/'
graph_path = '/data/graph'


def find_trade_day(current_dates:pd.Series, type):
    from_date = current_dates.min()
    to_date = current_dates.max()

    with data_api.Client() as client:
        calendar = client.get_factor_data(
            factor_name = 'trading_calendar',
            date_range = pd.date_range(
                start = str(int(from_date[:4]) - 1) + '1201',
                end = str(int(to_date[:4]) + 1) + '0131',
                inclusive = 'both'
            ),
            security_id = ['SSE']
        )
    
    trade_days = calendar.sort_values(['trading_day'])['trading_day'].values
    next_days = trade_days[1:]
    next_dict = dict(zip(trade_days[:-1], next_days))
    past_dict = dict(zip(next_days, trade_days[:-1]))
    if type == 'next':
        days = current_dates.map(next_dict)
    else:
        days = current_dates.map(past_dict)
    return days


def transform_trade_day(symbols:np.ndarray, dates:np.ndarray):
    from_date = dates.min()
    to_date = dates.max()

    with data_api.Client() as client:
        calendar = client.get_factor_data(
            factor_name = 'trading_calendar',
            date_range = pd.date_range(
                start = str(int(from_date[:4]) -1) + '1201',
                end = str(int(to_date[:4]) + 1) + '0131',
                inclusive = 'both'
            ),
            security_id = ['SSE']
        )
    calendar = calendar.sort_values(['trading_day'])['trading_day'].values

    with data_api.Client() as client:
        trade_status = client.get_factor_data(
            factor_name = 'eod_prices',
            date_range = pd.date_range(
                start = str(int(from_date[:4]) - 1) + '1201', 
                end = str(int(to_date[:4]) + 1) + '0131',
                inclusive = 'both'
            )
        )
        trade_status['suspension_type'] = (trade_status['trade_status'] == '交易').astype(int)
        trade_status = trade_status.pivot_table(index='trade_day', columns='security_id', values='suspension_type', fill_value=1)
        trade_status = trade_status.reindex(calendar).sort_index().fillna(1)
    
    def get_trade_day(status, date):
        trading_index = np.flatnonzero(status == 1)
        post_index = trading_index[calendar[status == 1] >= date]
        return calendar[post_index[0]] if post_index.size > 0 else None
    
    def get_trade_day2(date):
        return calendar[calendar > date][0]
    
    trading_days = np.full(len(dates), None, dtype=object)
    for i in tqdm(range(len(symbols)), desc='日期转换成当日或下一日的交易日', total=len(symbols)):
        s = symbols[i]
        d = dates[i]
        # if s in trade_status.columns:
        #   status = trade_status[s].values
        #   tradingg_days[i] = get_trade_day(status, d)
        trading_days[i] = get_trade_day2(d)
    return trading_days.astype(str)


def graph_cumulate(index, cols:list, labels:list, colors:list, save_path, win_col=None, area_col=[], interval_x=5, y2_down=0.2, y2_up=None, axvline=False):
    fig, ax1 = plt.subplots(figsize=(15, 8))
    x = np.arange(len(index), dtype=float)
    for i, col in enumerate(cols):
        ax1.plot(x, col, label=labels[i], color=colors[i], linewidth=2.5)
    
    if win_col is not None:
        ax2 = ax1.twinx()
        ax2.bar(x, win_col, color='darkblue', alpha=0.3, label='胜率')
        ax2.axhline(y=0.5, color='black', linestyle='--', linewidth=1.5)
        ax2.set_ylim(y2_down, y2_up)
    
    if len(area_col):
        ax2 = ax1.twinx()
        label_ax2 = ['(除法)超额收益', '(减法)超额收益']
        for i, col in enumerate(area_col):
            ax2.fill_between(x, col, alpha=0.3, label=label_ax2[i])
        
    ax1.set_xticks(x[::interval_x])
    ax1.set_xticklabels([str(v) for v in index[::interval_x]], rotation=90, ha='center')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ([], [])
    if win_col is not None or len(area_col):
        lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    if axvline:
        plt.axvline(x=np.where(index == 0)[0][0], linestyle='--', color='black', linewidth=1)
    
    plt.tight_layout()
    plt.savefig(save_path)


def graph_bar(index, cols:list, labels:list, colors:list, save_path, width=0.6, win_col=[], interval_x=5, y2_down=0.9, y2_up=None):
    fig, ax1 = plt.subplots(figsize=(15, 8))
    x = np.arange(len(index), dtype=float)
    for i, col in enumerate(cols):
        ax1.bar(x, col, label=labels[i], color=colors[i], linewidth=1.5, width=width)
    if len(win_col):
        ax2 = ax1.twinx()
        ax2.bar(x, win_col, color='darkblue', alpha=0.3, label='盈亏比')
        ax2.axhline(y=1, color='black', linestyle='--', linewidth=1.5)
        ax2.set_ylim(y2_down, y2_up)
    
    ax1.set_xticks(x[::interval_x])
    ax1.set_xticklabels([str(v) for v in index[::interval_x]], rotation=90, ha='center')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ([], [])
    if len(win_col):
        lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')

    plt.tight_layout()
    plt.savefig(save_path)


def graph_twins(index, cols:list, labels:list, colors:list, save_path, interval_x=5):
    fig, ax1 = plt.subplots()
    ax1.plot(index, cols[0], label=labels[0], color=colors[0])
    ax2 = ax1.twinx()
    ax2.plot(index, cols[1], label=labels[1], color=colors[1])
    ax1.set_xticks(index[::interval_x])
    for label in ax1.get_xticklabels():
        label.set_ratation(90)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1+ labels2, loc='best')
    plt.tight_layout()
    plt.savefig(save_path)


def ret_around_window(code, date, days_pre:int, days_post:int, calendar, price):
    index = price.index.to_numpy()
    price = price.values
    post_index = np.where(calendar >= date)[0]
    if post_index.size > 0:
        start_index = post_index[0]
        first_index = max(0, start_index - days_pre)
        last_index = min(len(price), start_index + days_post + 1)

        rets = np.diff(price) / price[:-1]
        rets = np.insert(rets, 0, 0)
        rets = np.nan_to_num(rets, 0)
        rets_split = rets[first_index:last_index]
        rets_split[0] = 0
        index_split = index[first_index:last_index]

        hold_days = np.arange(first_index - start_index, last_index - start_index)
        return pd.DataFrame({
            'security_id': code,
            'buy_date': date,
            'ret': rets_split,
            'trading_day': index_split,
            'hold_day': hold_days
        })
    
    else:
        print(f'----- {code} 在 {date} 当日及之后无行情数据')
        return pd.DataFrame(columns=['security_id', 'buy_date', 'ret', 'trading_day', 'hold_day'])
    

def main_ret_around_window(df, select_gro, select_hold_days:list):
    if 'group' not in df.columns:
        df['group'] = 1
    
    df = df[df['group'].notna()]
    with data_api.Client() as client:
        calendar = client.get_factor_data(
            factor_name = 'trading_calendar', 
            date_range = pd.date_range(
                start = '20100101',
                end = datetime.datetime.today().strftime('%Y%m%d'),
                inclusive = 'both'
            ),
            security_id=['SSE']
        )
    calendar = calendar.sort_values(['trading_day'])['trading_day'].values[:-1]

    cum_rets1 = {}
    cum_rets2 = {}
    select = pd.DataFrame()
    for gro in np.sort(df['group'].unique()):
        split = df[df['group'] == gro].copy(deep=True)
        events = split[['security_id', 'next_trading_day']].values
        securities = split['security_id'].unique()
        prices = pd.read_parquet(f'{data_path}/basic/open_price.parquet')[list(securities)]
        prices = prices.sort_index().ffill()

        with ProcessPoolExecutor(40) as pool:
            futures = list(pool.submit(ret_around_window, code, date, 30, 90, calendar, prices[code]) for code, date in events)
            results = []
            for f in tqdm(as_completed(futures), total=len(futures), desc=gro + '获取窗口期收益'):
                r = f.result()
                if r is not None:
                    results.append(r)
        hold_info = pd.concat(results, axis=0)
        if gro == select_gro:
            select = hold_info[hold_info['hold_day']]
            select.to_csv(f'{data_path}/test.csv', index=True)
        
        cum_ret = hold_info.groupby('hold_day')['ret'].mean().sort_index().cumsum()
        cum_ret = cum_ret - cum_ret.loc[0]
        cum_rets1[gro] = cum_ret

        hold_info['ret'] = np.where(hold_info['hold_day'] == 0, 0, hold_info['ret'])
        rets = (hold_info[hold_info['hold_day'].isin(select_hold_days)]
                .drop_duplicates(subset=['trading_day', 'security_id'], keep='first')
                .pivot(index='trading_day', columns='security_id', values='ret'))
        rets = rets.reindex(calendar[calendar > '20210101']).sort_index()
        cum_ret = rets.mean(axis=1).fillna(0).cumsum()
        cum_rets2[gro] = cum_ret

    graph_cumulate(
        index = list(cum_rets1.values())[0].index,
        cols = [col for col in list(cum_rets1.values())],
        labels = [name for name in list(cum_rets1.keys())],
        colors = sns.color_palette('tab10', n_colors=len(cum_rets1)),
        save_path = f'{graph_path}/cumret_window.png'
    )
    graph_cumulate(
        index = list(cum_rets2.values())[0].index,
        cols = [col for col in list(cum_rets2.values())],
        labels = [name for name in list(cum_rets2.keys())],
        colors = sns.color_palette('tab10', n_colors=len(cum_rets2)),
        save_path = f'{graph_path}/cumret_times.png',
        axvline = False,
        interval_x = 90
    )
    return select


def get_Index_ret(from_date, to_date, Index_id):
    with data_api.Client() as client:
        df = client.get_factor_data(
            factor_name = 'index_eod_prices',
            date_range = pd.date_range(start=from_date, end=to_date, inclusive='both'),
            security_id = [Index_id]
        )[['trading_day', 'security_id', 'open']]
    df = df.sort_values(by=['trading_day'])
    df['Index_ret'] = df['open'].pct_change().ffill().fillna(0)
    df = df.set_index('trading_day')
    return df['Index_ret']


def strategy_by_year(strategy_ret, Index_ret):
    years = pd.to_datetime(strategy_ret.index).year
    cum_ret = (strategy_ret + 1).cumprod()
    cum_Index_ret = (Index_ret + 1).cumprod()
    cum_ex_ret = cum_ret / cum_Index_ret - 1
    ex_ret = ((cum_ex_ret + 1) / (cum_ex_ret + 1).shift(1) - 1).fillna(0)

    ret_annual = (strategy_ret + 1).groupby(years).prod() -1 
    Index_annual = (Index_ret + 1).groupby(years).prod() - 1
    ExRet_annual = ret_annual - Index_annual

    AbNV_cummax = cum_ret.groupby(years).cummax()
    AbNV_drawdown = cum_ret / AbNV_cummax - 1
    AbMaxDrawdown_annual = AbNV_drawdown.groupby(years).min()

    ExNV_cummax = (cum_ex_ret + 1).groupby(years).cummax()
    ExNV_drawdown = (cum_ex_ret + 1) / ExNV_cummax - 1
    ExMaxDrawdown_annual = ExNV_drawdown.groupby(years).min()

    ret_mean = ex_ret.groupby(years).mean()
    ret_std = ex_ret.groupby(years).std()
    sharpe_annual = ret_mean / ret_std * np.sqrt(252)

    metrics = pd.DataFrame({
        '策略收益率': ret_annual,
        '基准收益率': Index_annual,
        '超额收益率': ExRet_annual,
        '策略最大回撤': AbMaxDrawdown_annual,
        '超额最大回撤': ExMaxDrawdown_annual,
        '夏普比率': sharpe_annual,
    }, index=sorted(years.unique()))

    annual_ret = np.prod(1 + strategy_ret) ** (252 / strategy_ret.shape[0]) - 1
    annual_Index_ret = np.prod(1 + Index_ret) ** (252 / Index_ret.shape[0]) - 1
    annual_ExRet = (cum_ex_ret[-1] + 1) ** (252 / cum_ex_ret.shape[0]) - 1
    AbNV_cummax = cum_ret.cummax()
    AbNV_drawdown = cum_ret / AbNV_cummax - 1
    annual_AbMaxDrawdown = AbNV_drawdown.min()
    ExNV_cummax = (cum_ex_ret + 1).cummax()
    ExNV_drawdown = (cum_ex_ret + 1) / ExNV_cummax - 1
    annual_ExMaxDrawdown = ExNV_drawdown.min()

    ret_std = ex_ret.std()
    annual_sharpe = annual_ExRet / (ret_std * np.sqrt(252))

    metrics.loc['年化'] = [annual_ret, annual_Index_ret, annual_ExRet, annual_AbMaxDrawdown, annual_ExMaxDrawdown, annual_sharpe]
    print(metrics)
    metrics.to_csv(f'{data_path}/result/metrics_by_year.csv')


def get_calendar(from_date, to_date):
    with data_api.Client() as client:
        df = client.get_factor_data(
            factor_name = 'trading_calendar',
            date_range = pd.date_range(start=from_date, end=to_date, inclusive='both'),
            security_id = ['SSE']
        ).sort_values(by=['trading_day'])
    return df[['trading_day']].reset_index(drop=True)