# `tutorials/` folder structure

Files tracked by git, without image files (.png, .jpg, .gif, .svg). Regenerate from the repo root with:

```bash
git ls-files tutorials | grep -viE '\.(png|jpe?g|gif|svg)$' | tree --fromfile
```

```text
.
└── tutorials
    ├── 01-linear-regression
    │   ├── 01_model_representation_for_linear_regression.qmd
    │   ├── 02_cost_function_and_gradient_descent.qmd
    │   ├── 03_linear_regression_multiple_variables.qmd
    │   ├── 04_feature_scaling_and_learning_rate.qmd
    │   ├── 05_gradient_descent_vs_normal_equation_vs_sklearn.qmd
    │   ├── 06_feature_scaling_vs_gradient_descent.qmd
    │   ├── diabetes_bmi.csv
    │   ├── _metadata.yml
    │   └── notebooks
    │       ├── 01_model_representation_for_linear_regression.ipynb
    │       ├── 02_cost_function_and_gradient_descent.ipynb
    │       ├── 03_linear_regression_multiple_variables.ipynb
    │       ├── 04_feature_scaling_and_learning_rate.ipynb
    │       ├── 05_gradient_descent_vs_normal_equation_vs_sklearn.ipynb
    │       └── 06_feature_scaling_vs_gradient_descent.ipynb
    ├── 02-logistic-regression
    │   ├── 01_classification_and_logistic_regression_model_files
    │   │   └── figure-pdf
    │   │       ├── cell-12-output-1.pdf
    │   │       ├── cell-13-output-1.pdf
    │   │       ├── cell-15-output-2.pdf
    │   │       ├── cell-16-output-1.pdf
    │   │       ├── cell-4-output-1.pdf
    │   │       ├── cell-5-output-1.pdf
    │   │       ├── cell-6-output-1.pdf
    │   │       ├── cell-7-output-2.pdf
    │   │       └── cell-8-output-2.pdf
    │   ├── 01_classification_and_logistic_regression_model.html
    │   ├── 01_classification_and_logistic_regression_model.qmd
    │   ├── 02_logistic_cost_function.qmd
    │   ├── 03_gradient_descent_and_scikit_learn.qmd
    │   ├── 04_multiclass_softmax_regression.qmd
    │   ├── _metadata.yml
    │   └── notebooks
    │       ├── 01_classification_and_the_logistic_regression_model.ipynb
    │       ├── 02_the_logistic_cost_function.ipynb
    │       ├── 03_gradient_descent_and_scikit_learn.ipynb
    │       └── 04_multiclass_softmax_regression.ipynb
    ├── 03-overfitting-regularization
    │   ├── _metadata.yml
    │   └── README.md
    ├── 04-support-vector-machines
    │   ├── _metadata.yml
    │   └── README.md
    ├── 05-pytorch
    │   ├── 01_tensors.qmd
    │   ├── 02_autograd.qmd
    │   ├── 03_linear_regression.qmd
    │   ├── 04_logistic_regression.qmd
    │   ├── 05_on_backward_jvp.qmd
    │   ├── data
    │   │   ├── ecg
    │   │   │   └── ecg.csv
    │   │   └── FashionMNIST
    │   │       └── raw
    │   │           ├── t10k-images-idx3-ubyte
    │   │           ├── t10k-images-idx3-ubyte.gz
    │   │           ├── t10k-labels-idx1-ubyte
    │   │           ├── t10k-labels-idx1-ubyte.gz
    │   │           ├── train-images-idx3-ubyte
    │   │           ├── train-images-idx3-ubyte.gz
    │   │           ├── train-labels-idx1-ubyte
    │   │           └── train-labels-idx1-ubyte.gz
    │   ├── datasets
    │   │   └── MNIST
    │   │       └── raw
    │   │           ├── t10k-images-idx3-ubyte
    │   │           ├── t10k-images-idx3-ubyte.gz
    │   │           ├── t10k-labels-idx1-ubyte
    │   │           ├── t10k-labels-idx1-ubyte.gz
    │   │           ├── train-images-idx3-ubyte
    │   │           ├── train-images-idx3-ubyte.gz
    │   │           ├── train-labels-idx1-ubyte
    │   │           └── train-labels-idx1-ubyte.gz
    │   ├── _metadata.yml
    │   ├── notebooks
    │   │   ├── 01_tensors.ipynb
    │   │   ├── 02_autograd.ipynb
    │   │   ├── 03_linear_regression.ipynb
    │   │   ├── 04_logistic_regression.ipynb
    │   │   └── 05_on_backward_jvp.ipynb
    │   └── tools
    │       └── make_figures.py
    ├── 06-neural-networks
    │   ├── 01_shallow_network_from_scratch.qmd
    │   ├── 02_deep_network_from_scratch.qmd
    │   ├── 03_multilayer_perceptron_pytorch.qmd
    │   ├── _metadata.yml
    │   └── notebooks
    │       ├── 01_shallow_network_from_scratch.ipynb
    │       ├── 02_deep_network_from_scratch.ipynb
    │       └── 03_multilayer_perceptron_pytorch.ipynb
    ├── 07-convolutional-neural-networks
    │   ├── cnn-basics
    │   │   └── cnn_for_mnist.ipynb
    │   ├── _metadata.yml
    │   ├── neural-style-transfer
    │   │   ├── neural_style_adam.py
    │   │   ├── neural_style_complex.py
    │   │   ├── neural_style_lbfgs.py
    │   │   ├── neural_style_norm_lbfgs.py
    │   │   └── neural_style_transfer.ipynb
    │   ├── siamese-neural-networks
    │   │   ├── resnet18_architecture.txt
    │   │   ├── siamese_BCE_mnist_fullset.ipynb
    │   │   ├── siamese_BCE_mnist_subset.ipynb
    │   │   └── siamese_triplet_loss_asian_market.ipynb
    │   └── transfer-learning
    │       ├── best_ant_bee_model_A.pt
    │       ├── resnet18_architecture.txt
    │       └── transfer_learning.ipynb
    ├── 08-recurrent-neural-networks
    │   ├── _metadata.yml
    │   └── README.md
    ├── assets
    │   ├── course-banner.lua
    │   ├── custom.scss
    │   └── preamble.tex
    ├── _quarto.yml
    └── TO-READ
        ├── 01-linear-regression
        │   ├── 01_model_representation_for_linear_regression.html
        │   ├── 01_model_representation_for_linear_regression.pdf
        │   ├── 02_cost_function_and_gradient_descent.html
        │   ├── 02_cost_function_and_gradient_descent.pdf
        │   ├── 03_linear_regression_multiple_variables.html
        │   ├── 03_linear_regression_multiple_variables.pdf
        │   ├── 04_feature_scaling_and_learning_rate.html
        │   ├── 04_feature_scaling_and_learning_rate.pdf
        │   ├── 05_gradient_descent_vs_normal_equation_vs_sklearn.html
        │   ├── 05_gradient_descent_vs_normal_equation_vs_sklearn.pdf
        │   ├── 06_feature_scaling_vs_gradient_descent.html
        │   └── 06_feature_scaling_vs_gradient_descent.pdf
        ├── 02-logistic-regression
        │   ├── 01_classification_and_logistic_regression_model.html
        │   ├── 01_classification_and_logistic_regression_model.pdf
        │   ├── 02_logistic_cost_function.html
        │   ├── 02_logistic_cost_function.pdf
        │   ├── 03_gradient_descent_and_scikit_learn.html
        │   ├── 03_gradient_descent_and_scikit_learn.pdf
        │   ├── 04_multiclass_softmax_regression.html
        │   └── 04_multiclass_softmax_regression.pdf
        ├── 05-pytorch
        │   ├── 01_tensors.html
        │   ├── 01_tensors.pdf
        │   ├── 02_autograd.html
        │   ├── 02_autograd.pdf
        │   ├── 03_linear_regression.html
        │   ├── 03_linear_regression.pdf
        │   ├── 05_on_backward_jvp.html
        │   └── 05_on_backward_jvp.pdf
        └── 06-neural-networks
            ├── 01_shallow_network_from_scratch.html
            ├── 01_shallow_network_from_scratch.pdf
            ├── 02_deep_network_from_scratch.html
            ├── 02_deep_network_from_scratch.pdf
            ├── 03_multilayer_perceptron_pytorch.html
            └── 03_multilayer_perceptron_pytorch.pdf

34 directories, 127 files
```
