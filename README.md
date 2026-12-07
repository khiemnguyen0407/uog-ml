# uog-ml: Machine Learning at the University of Glasgow

This repository collects my teaching materials for two courses at the James Watt School of Engineering, University of Glasgow:

- **ENG4200**: *Introduction to Artificial Intelligence and Machine Learning 4*, Lectures 0–5;
- **ENG5337**: *Advanced Artificial Intelligence and Machine Learning 5*, Lectures 6–8.

For every lecture there are slides and, from Lecture 1 on, self-study labs with worked code that you run yourself.

> [!NOTE]
> The materials were substantially renovated in 2026. The lectures are now numbered 0–8, and every lecture from 1 to 8 has its own set of self-study labs. The old materials have been removed from the repository; most of them remain in its git history.

## Where to start

Everything is ready to read in the two `TO-READ` folders; you do not need to install anything to read them:

- [`slides/TO-READ/`](slides/TO-READ): the lecture slides, as HTML (reveal.js, for viewing in a browser) and as a PDF handout;
- [`tutorials/TO-READ/`](tutorials/TO-READ): the self-study labs, as HTML and PDF, one folder per lecture.

To run the code of a lab yourself, open its notebook in `tutorials/<chapter>/notebooks/`. The notebooks contain the same text and code as the labs, already run, so you can compare your results.

## Lectures and labs

| Lecture | Topic | Self-study labs |
|:-:|:--|:-:|
| 0 | Introduction to machine learning: supervised learning, regression and classification | – |
| 1 | Linear regression: (1a) one feature, the cost function and gradient descent; (1b) many features, vectorisation, feature scaling | 1.1–1.6 |
| 2 | Logistic regression: (2a) binary classification; (2b) multiclass classification with softmax regression | 2.1–2.4 |
| 3 | Overfitting, regularisation and model selection | 3.1–3.4 |
| 4 | Support vector machines: maximum margin, Lagrange multipliers and the KKT conditions, the dual problem, kernels | 4.1–4.4 |
| 5 | Neural networks: (5a) forward propagation; (5b) backpropagation, deep networks and training; (5c) the mathematics behind backpropagation; optional appendix on matrix calculus | 5.1–5.3 |
| 6 | PyTorch: tensors, automatic differentiation and the training loop | 6.1–6.5 |
| 7 | Convolutional neural networks: (7a) convolution; (7b) CNN layers and architectures; (7c) transfer learning, face verification, neural style transfer | 7.1–7.8 |
| 8 | Recurrent neural networks: (8a) the RNN; (8b) language models; (8c) GRU, LSTM, bidirectional and deep RNNs | 8.1–8.4 |

### The self-study labs

- **1. Linear regression**: 1.1 model representation; 1.2 cost function and gradient descent; 1.3 multiple linear regression; 1.4 feature scaling and the learning rate; 1.5 gradient descent, normal equation and scikit-learn; 1.6 why feature scaling helps gradient descent.
- **2. Logistic regression**: 2.1 classification and the logistic regression model; 2.2 the logistic cost function; 2.3 gradient descent and scikit-learn; 2.4 multiclass classification with softmax regression.
- **3. Overfitting and regularisation**: 3.1 underfitting and overfitting; 3.2 regularised linear regression; 3.3 regularised logistic regression; 3.4 model selection and cross-validation.
- **4. Support vector machines**: 4.1 Lagrange multipliers and the KKT conditions; 4.2 the maximum-margin classifier and its dual; 4.3 the soft margin and the hinge loss; 4.4 kernels and SVMs in practice.
- **5. Neural networks**: 5.1 a network with one hidden layer, from scratch; 5.2 a deep network from scratch; 5.3 neural networks in PyTorch.
- **6. PyTorch**: 6.1 tensors; 6.2 automatic differentiation; 6.3 linear regression; 6.4 logistic regression; 6.5 Jacobians, VJPs and JVPs: what `backward()` really computes.
- **7. Convolutional neural networks**: 7.1 a CNN from scratch; 7.2 CNNs in PyTorch; 7.3 residual networks; 7.4 transfer learning and data augmentation; 7.5 object detection with a tiny YOLO; 7.6 image segmentation with U-Net; 7.7 face verification with the triplet loss; 7.8 neural style transfer.
- **8. Recurrent neural networks**: 8.1 an RNN from scratch; 8.2 a character-level language model; 8.3 vanishing gradients, GRU and LSTM; 8.4 classifying ECG signals with recurrent networks.

Most labs follow the same pattern: implement a method from scratch in NumPy, check it (for example, gradients against finite differences), then compare it with scikit-learn or PyTorch.

## Repository layout

```text
slides/
  NN_<topic>.qmd       lecture sources (Quarto), one per lecture
  TO-READ/             rendered slides: .html and .pdf
  figures/             figures used in the slides
  scripts/             make_figures_lectureNN.py, which regenerate the figures
tutorials/
  NN-<topic>/          the labs of lecture NN: .qmd sources, notebooks/, data/
  TO-READ/             rendered labs: .html and .pdf
  assets/              shared styles and filters for the rendered labs
slides_tree.md         list of all files in slides/
tutorials_tree.md      list of all files in tutorials/
student-surveys/       results of the student course surveys (PDF)
```

## Running the labs

The labs were tested with Python 3.14, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, matplotlib 3.11 and PyTorch 2.13. To install the packages they use:

```bash
pip install numpy scipy pandas matplotlib scikit-learn torch torchvision sympy ipywidgets tqdm pillow jupyter
```

- **Minimum versions**: Labs 3.1, 3.2 and 3.4 need scikit-learn 1.9 or newer, and Labs 4.1 and 4.2 need SciPy 1.16 or newer.
- **GPU**: not needed. The labs of Lectures 1–4 and 8 run on a laptop CPU, each in a few minutes at most. The labs of Lecture 7, and some of Lectures 5 and 6, use a GPU when one is available; on a CPU they run more slowly.
- **Downloads**: some labs of Lectures 5–7 download a data set (for example MNIST) or pretrained weights the first time they run. All other data come with the repository, in the lab's chapter folder, or with scikit-learn.

## Rendering the slides and labs

This section is for instructors who want to change the materials. The slides and labs are [Quarto](https://quarto.org) documents; the PDFs also need a LaTeX installation with XeLaTeX.

```bash
# in slides/
quarto render                              # all lectures: HTML and PDF
# in tutorials/
quarto render                              # all labs: HTML and PDF
quarto render 06-pytorch/01_tensors.qmd    # a single lab
```

- The rendered files are written to the `TO-READ` folders.
- The labs use Quarto's freeze option: a full render of `tutorials/` re-runs only the labs whose source has changed. Rendering a single file always re-runs its code.
- The figures in the slides are generated by the scripts in `slides/scripts/`, for example `python slides/scripts/make_figures_lecture03.py`. They use fixed random seeds, so the numbers quoted on the slides can be reproduced.

## Notes

- I taught **ENG4200** in the academic years 2023–24 and 2024–25. Since 2025–26 it has been taught by my colleagues, so the materials they provide may differ from these.
- Katy and I have been teaching **ENG5337** since the academic year 2024–25.

## Acknowledgements

The teaching materials are very much inspired by Andrew Ng's lectures:

- his courses on Coursera;
- his Stanford lectures ([YouTube playlist](https://www.youtube.com/watch?v=jGwO_UgTS7I&list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU)).
