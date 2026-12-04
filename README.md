# FedIntR: Federated Learning with Intermediate Representation Regularization

Code for the paper **"Federated Learning with Intermediate Representation Regularization"**, IEEE International Conference on Big Data and Smart Computing (BigComp), 2023.

**Ye Lin Tun, Chu Myaet Thwal, Yu Min Park, Seong-Bae Park, Choong Seon Hong**<br>
Kyung Hee University

[[Paper (IEEE Xplore)]](https://doi.org/10.1109/BigComp57234.2023.00017) [[arXiv]](https://arxiv.org/abs/2210.15827)

When client data are heterogeneous (non-IID), local training drifts away from the global model and federated learning performs worse. Methods such as MOON and FedCKA regularize local training with representations from one or two specific layers.

**FedIntR** uses the representations of all intermediate layers. For each layer, a contrastive loss pulls the local model's representation towards the global model's and away from the previous local model's. The layer losses are combined with weights computed from the similarity between local and global representations, so no layers have to be chosen by hand.

<p align="center"><img src="media/fedintr-local-loss.png" width="100%"></p>

*Local loss in FedIntR. Representations from the global model, the previous local model and the current local model give layer-wise losses and layer-wise weights; their weighted sum is added to the cross-entropy loss.*

## Results

Test accuracy (%) with 10 clients and Dirichlet β = 0.5. μ is tuned for each method; the best value is in parentheses.

| Method | Fashion-MNIST | SVHN | CIFAR-10 | CIFAR-100 |
|---|---|---|---|---|
| FedAvg | 88.90 | 86.04 | 65.82 | 40.43 |
| FedCKA | 88.85 (3) | 86.47 (1) | 66.55 (0.1) | **41.91** (10) |
| FedProx | 88.95 (0.001) | 86.42 (0.01) | 65.03 (0.01) | 39.91 (0.1) |
| MOON | **89.15** (1) | 86.61 (10) | 66.35 (5) | 40.46 (0.1) |
| **FedIntR** | **89.15** (10) | **87.17** (10) | **67.23** (3) | 41.48 (10) |

## Repository structure

| File | Contents |
|---|---|
| `fedintr.ipynb` | FedIntR (the proposed method) |
| `fedavg.ipynb`, `fedprox.ipynb`, `moon.ipynb`, `fedcka.ipynb` | Baselines: [FedAvg](https://arxiv.org/abs/1602.05629), [FedProx](https://arxiv.org/abs/1812.06127), [MOON](https://arxiv.org/abs/2103.16257) and [FedCKA](https://arxiv.org/abs/2112.00407) |
| `dirichlet_data_distribution.ipynb` | Splits the training set across clients with a Dirichlet distribution |
| `federated_learning.py` | Local training for each method and FedAvg aggregation (FedIntR is `local_update_fedir`) |
| `model.py` | CNN (Fashion-MNIST, SVHN, CIFAR-10) and ResNet-20 (CIFAR-100), with projection heads for the intermediate representations |
| `training.py` | Dataset and training settings, image dataset and evaluation |
| `cka.py` | CKA similarity, used by FedCKA |
| `utils.py` | Logging and plotting helpers |
| `20221201_torch_env.yml` | Conda environment used for the experiments; it includes packages this code does not need |

## Setup

```bash
conda env create -f 20221201_torch_env.yml
```

Alternatively, install PyTorch, torchvision, tqdm, numpy, matplotlib and Jupyter.

## Usage

**1. Prepare the data.** The notebooks read datasets as image folders, one subfolder per class:

```
../datasets/cifar_10/
├── train/
│   ├── airplane/  0.png ... 4999.png
│   ├── ...
│   └── truck/
└── test/
    └── ...
```

The dataset names used in the code are `fashion_mnist`, `svhn`, `cifar_10` and `cifar_100` (see `get_config` in `training.py`).

**2. Split the data across clients.** Run `dirichlet_data_distribution.ipynb` with the chosen `dataset_name`, `num_clients` and `beta` (smaller `beta` means more heterogeneous clients). The splits are written to `./client_data/<dataset>_c_<num_clients>_beta_<beta>/`.

**3. Train.** Set the same `dataset_name`, `num_clients` and `beta` in `fedintr.ipynb` or one of the baseline notebooks, choose `mu`, and run it. Checkpoints, logs and plots are written to `./output/`, and training resumes automatically from the last saved round.

Training settings (100 rounds, 10 local epochs, SGD with learning rate 0.01, batch size 512) are in `get_config` in `training.py`.

## Acknowledgements

The ResNet-20 implementation is adapted from [akamaster/pytorch_resnet_cifar10](https://github.com/akamaster/pytorch_resnet_cifar10), and the CKA implementation from [jayroxis/CKA-similarity](https://github.com/jayroxis/CKA-similarity).

## Citation

```bibtex
@inproceedings{tun2023fedintr,
  title     = {Federated Learning with Intermediate Representation Regularization},
  author    = {Tun, Ye Lin and Thwal, Chu Myaet and Park, Yu Min and Park, Seong-Bae and Hong, Choong Seon},
  booktitle = {IEEE International Conference on Big Data and Smart Computing (BigComp)},
  pages     = {56--63},
  year      = {2023},
  doi       = {10.1109/BigComp57234.2023.00017}
}
```

## License

BSD 3-Clause, see [LICENSE](LICENSE).
