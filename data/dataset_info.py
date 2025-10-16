# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from .interleave_datasets import UnifiedEditIterableDataset
from .t2i_dataset import T2IIterableDataset
from .vlm_dataset import SftJSONLIterableDataset


DATASET_REGISTRY = {
    't2i_pretrain': T2IIterableDataset,
    'vlm_sft': SftJSONLIterableDataset,
    'unified_edit': UnifiedEditIterableDataset,
}


DATASET_INFO = {
    't2i_pretrain': {
        't2i': {
            'data_dir': '/users/bchen/BAGEL/datasets/bagel_sft/bagel_train_realistic_parquet_data_1166+1852', # path of the parquet files
            'num_files': 8, # number of data units to be sharded across all ranks and workers
            'num_total_samples': 3018, # number of total samples in the dataset
        },
    },
    # 't2i_pretrain': {
    #     't2i': {
    #         'data_dir': '/capstor/scratch/cscs/bchen/BAGEL/datasets/bagel_example/t2i', # path of the parquet files
    #         'num_files': 10, # number of data units to be sharded across all ranks and workers
    #         'num_total_samples': 1000, # number of total samples in the dataset
    #     },
    # },
    # 'unified_edit':{
    #     'seedxedit_multi': {
    #         'data_dir': '/capstor/scratch/cscs/bchen/BAGEL/datasets/bagel_sft/bagel_train_realistic_parquet_data_1166',
    #         'num_files': 4,
    #         'num_total_samples': 1166,
    #         "parquet_info_path": '/capstor/scratch/cscs/bchen/BAGEL/datasets/bagel_sft/parquet_info/bagel_sft.json', # information of the parquet files
	# 	},
    # },
    # 'vlm_sft': {
    #     'llava_ov': {
	# 		'data_dir': '/capstor/scratch/cscs/bchen/BAGEL/bagel_example/vlm/images',
	# 		'jsonl_path': '/capstor/scratch/cscs/bchen/BAGEL/bagel_example/vlm/llava_ov_si.jsonl',
	# 		'num_total_samples': 1000
	# 	},
    # },
}