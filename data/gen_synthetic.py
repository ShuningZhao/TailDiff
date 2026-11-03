"""
Generate synthetic data.

Produces correlated multivariate return scenarios that combine
Gaussian, AR(1), and GARCH(1,1) dynamics (§5.1 in the paper).
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from os.path import join, isfile
from statsmodels.stats.moment_helpers import corr2cov
from sklearn.datasets import make_sparse_spd_matrix


def transform_1d(row_type, r, n_cols, alpha, beta, w):
    """
    Transform a Gaussian noise vector into a 1-d return series.

    :param row_type: model type (e.g. 'Gauss', 'AR50', 'GARCH-T5')
    :param r: a vector of Gaussian noise
    :param n_cols: number of timestamps
    :param alpha: alpha in GARCH model
    :param beta: beta in GARCH model
    :param w: w in GARCH model
    """
    if row_type == 'Gauss':
        tmp_data = r[1:]
    elif 'AR' in row_type and 'GARCH' not in row_type:
        tmp_data = 0 * r

        coef = float(row_type.split('AR')[1])

        for k in range(1, r.shape[0]):
            tmp_data[k] = coef / 100 * tmp_data[k - 1] + r[k - 1]

        tmp_data = np.delete(tmp_data, 0)

    elif 'GARCH' in row_type:
        # GARCH with Gaussian noise
        if row_type  == 'GARCH':
            eps = r
        # GARCH with Student noise
        elif '-T' in row_type:
            deg_free = int(row_type.split('-T')[1])
            eps = r / np.sqrt(np.random.chisquare(df=deg_free, size=r.shape[0]) / deg_free)
        else:
            eps = 0 * r

        delt_squ = 0 * eps
        tmp_data = 0 * eps

        for k in range(1, r.shape[0]):
            delt_squ[k] = w + alpha * tmp_data[k - 1] ** 2 + beta * delt_squ[k - 1]
            tmp_data[k] = np.sqrt(delt_squ[k]) * eps[k]

        tmp_data = np.delete(tmp_data, 0)

    else:
        tmp_data = 0 * r

    return tmp_data[n_cols:]


def extract_data_info(data_name):
    raw_row_type_list = data_name.split('+')
    row_type_list = []
    for row_type_str in raw_row_type_list:
        row_type = row_type_str.split('_')[1]
        row_type_num = int(row_type_str.split('_')[0])
        row_type_list.extend([row_type] * row_type_num)
    return row_type_list


def gen_data(data_name, length, n_rows, n_cols, data_root):
    """Generate *length* multivariate return scenarios and write to CSV."""
    print('+ ' * 5 + data_name + ' +' * 5)
    parent_data_path = join(data_root, 'gan_data')
    data_path = join(parent_data_path, data_name)
    os.makedirs(data_path, exist_ok=True)

    row_type_list = extract_data_info(data_name)
    assert len(row_type_list) == n_rows

    basic_info_path = join(data_path, 'basic_info.npz')

    if isfile(basic_info_path):
        basic_info = np.load(basic_info_path)
        mean = basic_info['mean']
        cov = basic_info['cov']
        std = np.sqrt(np.diag(cov))
        autocoef_l = basic_info['autocoef']
        alpha_l = basic_info['alpha']
        beta_l = basic_info['beta']
        w_l = basic_info['w']
    else:
        mean = np.zeros(n_rows)
        corr = np.abs(make_sparse_spd_matrix(n_rows, alpha=0.0, norm_diag=True))
        std =  np.random.uniform(0.3, 0.5, n_rows) / np.sqrt(250 * n_cols)
        cov = corr2cov(corr, std)
        autocoef_l = np.random.uniform(-0.15, 0.15, n_rows)
        alpha_l = np.random.uniform(0.08, 0.12, n_rows)
        beta_l = np.random.uniform(0.825, 0.875, n_rows)
        w_l = np.random.uniform(0.03, 0.07, n_rows)
        np.savez(basic_info_path, mean=mean, cov=cov, autocoef=autocoef_l, alpha=alpha_l, beta=beta_l, w=w_l)

    for item in range(length):
        if item % max(1, int(length / 10)) == 0:
            print(item)
        tmp_data_l = []
        data_r = np.random.multivariate_normal(mean, cov, size=(2 * n_cols + 1)).T

        for i, row_type in enumerate(row_type_list):
            tmp_data = transform_1d(row_type, data_r[i, :], n_cols, alpha_l[i], beta_l[i], w_l[i])
            tmp_data_l.append(tmp_data)

        data_raw = np.stack(tmp_data_l)
        data = data_raw / np.tile(np.std(data_raw, 1), (n_cols, 1)).T * np.tile(std, (n_cols, 1)).T

        df = pd.DataFrame(data).T
        df.columns = row_type_list

        df.to_csv(join(data_path, "%d.csv" % (item + 1)), index=False)


if __name__ == "__main__":
    import argparse
    from utils.config import load_config

    parser = argparse.ArgumentParser(description="Generate synthetic multivariate return data")
    parser.add_argument("--data_name", type=str, help="dataset name")
    parser.add_argument("--len", type=int, help="number of samples")
    parser.add_argument("--n_rows", type=int, help="number of assets")
    parser.add_argument("--n_cols", type=int, help="number of timestamps")
    parser.add_argument("--seed", type=int, default=7)
    opt = load_config(parser=parser)
    np.random.seed(opt.seed)

    gen_data(opt.data_name, opt.len, opt.n_rows, opt.n_cols, opt.data_root)