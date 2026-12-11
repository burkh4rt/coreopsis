#!/bin/bash

#SBATCH --job-name=coreopsis
#SBATCH --output=./logs/FL-%j.stdout
#SBATCH --partition=bbjq
#SBATCH --qos=bbj_priority
#SBATCH --gres=gpu:8
#SBATCH --time=10-00:00:00

export HF_HUB_OFFLINE=1
export WANDB_MODE=offline

source ~/.bashrc
source .venv/bin/activate

coreopsis run . standard \
	--stream \
	--run-config "
				 'fed-strategy'='${fed_strategy:-FedAvg}'
				 'output-home'='${output_home:-./output/c-fedavg10}'
				 'num-server-rounds'=${num_server_rounds:-10}
				 'datasets'='[$dsets_cfg]'
				 'training-config'='./src/coreopsis/config/training.yaml'
				 " \
	--federation-config "
						options.num-supernodes=${nsets}
						options.backend.client-resources.num-cpus=1
						options.backend.client-resources.num-gpus=1
						" \
	2>&1 | tee ./logs/federated.log
