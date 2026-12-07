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
    │   ├── 01_underfitting_and_overfitting.qmd
    │   ├── 02_regularised_linear_regression.qmd
    │   ├── 03_regularised_logistic_regression.qmd
    │   ├── 04_model_selection.qmd
    │   ├── _metadata.yml
    │   └── notebooks
    │       ├── 01_underfitting_and_overfitting.ipynb
    │       ├── 02_regularised_linear_regression.ipynb
    │       ├── 03_regularised_logistic_regression.ipynb
    │       └── 04_model_selection.ipynb
    ├── 04-support-vector-machines
    │   ├── 01_lagrange_multipliers_and_kkt.qmd
    │   ├── 02_hard_margin_svm_and_dual.qmd
    │   ├── 03_soft_margin_and_hinge_loss.qmd
    │   ├── 04_kernels.qmd
    │   ├── _metadata.yml
    │   └── notebooks
    │       ├── 01_lagrange_multipliers_and_kkt.ipynb
    │       ├── 02_hard_margin_svm_and_dual.ipynb
    │       ├── 03_soft_margin_and_hinge_loss.ipynb
    │       └── 04_kernels.ipynb
    ├── 05-neural-networks
    │   ├── 01_shallow_network_from_scratch.qmd
    │   ├── 02_deep_network_from_scratch.qmd
    │   ├── 03_multilayer_perceptron_pytorch.qmd
    │   ├── _metadata.yml
    │   └── notebooks
    │       ├── 01_shallow_network_from_scratch.ipynb
    │       ├── 02_deep_network_from_scratch.ipynb
    │       └── 03_multilayer_perceptron_pytorch.ipynb
    ├── 06-pytorch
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
    ├── 07-convolutional-neural-networks
    │   ├── 01_convolutional_network_from_scratch.qmd
    │   ├── 02_convolutional_networks_pytorch.qmd
    │   ├── 03_residual_networks.qmd
    │   ├── 04_transfer_learning_and_data_augmentation.qmd
    │   ├── 05_object_detection.qmd
    │   ├── 06_image_segmentation_unet.qmd
    │   ├── 07_face_verification_triplet_loss.qmd
    │   ├── 08_neural_style_transfer.qmd
    │   ├── _metadata.yml
    │   ├── neural-style-transfer
    │   │   ├── neural_style_adam.py
    │   │   ├── neural_style_complex.py
    │   │   ├── neural_style_lbfgs.py
    │   │   ├── neural_style_norm_lbfgs.py
    │   │   └── neural_style_transfer.ipynb
    │   └── notebooks
    │       ├── 01_convolutional_network_from_scratch.ipynb
    │       ├── 02_convolutional_networks_pytorch.ipynb
    │       ├── 03_residual_networks.ipynb
    │       ├── 04_transfer_learning_and_data_augmentation.ipynb
    │       ├── 05_object_detection.ipynb
    │       ├── 06_image_segmentation_unet.ipynb
    │       ├── 07_face_verification_triplet_loss.ipynb
    │       └── 08_neural_style_transfer.ipynb
    ├── 08-recurrent-neural-networks
    │   ├── 01_rnn_from_scratch.qmd
    │   ├── 02_character_level_language_model.qmd
    │   ├── 03_gru_and_lstm.qmd
    │   ├── 04_sequence_classification_ecg.qmd
    │   ├── data
    │   │   ├── dinosaurs.txt
    │   │   └── ecg
    │   │       └── ecg.csv
    │   ├── _metadata.yml
    │   └── notebooks
    │       ├── 01_rnn_from_scratch.ipynb
    │       ├── 02_character_level_language_model.ipynb
    │       ├── 03_gru_and_lstm.ipynb
    │       └── 04_sequence_classification_ecg.ipynb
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
        ├── 03-overfitting-regularization
        │   ├── 01_underfitting_and_overfitting.html
        │   ├── 01_underfitting_and_overfitting.pdf
        │   ├── 02_regularised_linear_regression.html
        │   ├── 02_regularised_linear_regression.pdf
        │   ├── 03_regularised_logistic_regression.html
        │   ├── 03_regularised_logistic_regression.pdf
        │   ├── 04_model_selection.html
        │   └── 04_model_selection.pdf
        ├── 04-support-vector-machines
        │   ├── 01_lagrange_multipliers_and_kkt.html
        │   ├── 01_lagrange_multipliers_and_kkt.pdf
        │   ├── 02_hard_margin_svm_and_dual.html
        │   ├── 02_hard_margin_svm_and_dual.pdf
        │   ├── 03_soft_margin_and_hinge_loss.html
        │   ├── 03_soft_margin_and_hinge_loss.pdf
        │   ├── 04_kernels.html
        │   └── 04_kernels.pdf
        ├── 05-neural-networks
        │   ├── 01_shallow_network_from_scratch.html
        │   ├── 01_shallow_network_from_scratch.pdf
        │   ├── 02_deep_network_from_scratch.html
        │   ├── 02_deep_network_from_scratch.pdf
        │   ├── 03_multilayer_perceptron_pytorch.html
        │   └── 03_multilayer_perceptron_pytorch.pdf
        ├── 06-pytorch
        │   ├── 01_tensors.html
        │   ├── 01_tensors.pdf
        │   ├── 02_autograd.html
        │   ├── 02_autograd.pdf
        │   ├── 03_linear_regression.html
        │   ├── 03_linear_regression.pdf
        │   ├── 05_on_backward_jvp.html
        │   └── 05_on_backward_jvp.pdf
        ├── 07-convolutional-neural-networks
        │   ├── 01_convolutional_network_from_scratch.html
        │   ├── 01_convolutional_network_from_scratch.pdf
        │   ├── 02_convolutional_networks_pytorch.html
        │   ├── 02_convolutional_networks_pytorch.pdf
        │   ├── 03_residual_networks.html
        │   ├── 03_residual_networks.pdf
        │   ├── 04_transfer_learning_and_data_augmentation.html
        │   ├── 04_transfer_learning_and_data_augmentation.pdf
        │   ├── 05_object_detection.html
        │   ├── 05_object_detection.pdf
        │   ├── 06_image_segmentation_unet.html
        │   ├── 06_image_segmentation_unet.pdf
        │   ├── 07_face_verification_triplet_loss.html
        │   ├── 07_face_verification_triplet_loss.pdf
        │   ├── 08_neural_style_transfer.html
        │   └── 08_neural_style_transfer.pdf
        └── 08-recurrent-neural-networks
            ├── 01_rnn_from_scratch.html
            ├── 01_rnn_from_scratch.pdf
            ├── 02_character_level_language_model.html
            ├── 02_character_level_language_model.pdf
            ├── 03_gru_and_lstm.html
            ├── 03_gru_and_lstm.pdf
            ├── 04_sequence_classification_ecg.html
            └── 04_sequence_classification_ecg.pdf

39 directories, 188 files
```
