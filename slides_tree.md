# `slides/` folder structure

Files tracked by git, without image files (.png, .jpg, .gif, .svg). Regenerate from the repo root with:

```bash
git ls-files slides | grep -viE '\.(png|jpe?g|gif|svg)$' | tree --fromfile
```

```text
.
└── slides
    ├── 00_intro_machine_learning.qmd
    ├── 01_linear_regression.qmd
    ├── 02_logistic_regression.qmd
    ├── 03_overfitting_regularization.qmd
    ├── 04_support_vector_machines.qmd
    ├── 05_appendix_matrix_calculus.qmd
    ├── 05_neural_networks.qmd
    ├── 06_pytorch.qmd
    ├── 07_convolutional_neural_networks.qmd
    ├── 08_recurrent_neural_networks.qmd
    ├── beamercolorthemeCaltechBeaver.sty
    ├── beamerthemeCaltech.sty
    ├── data
    │   ├── diabetes_bmi.csv
    │   ├── diabetes.csv
    │   └── dinosaurs.txt
    ├── figures
    │   ├── UoG_colour.eps
    │   └── UoG_colour-eps-converted-to.pdf
    ├── filters
    │   └── build.lua
    ├── _quarto.yml
    ├── scripts
    │   ├── fonts
    │   │   └── xkcd-script.ttf
    │   ├── make_figures_lecture00.py
    │   ├── make_figures_lecture01.py
    │   ├── make_figures_lecture02.py
    │   ├── make_figures_lecture03.py
    │   ├── make_figures_lecture04.py
    │   ├── make_figures_lecture05.py
    │   ├── make_figures_lecture06.py
    │   ├── make_figures_lecture07.py
    │   └── make_figures_lecture08.py
    ├── styles
    │   ├── beamer-header.tex
    │   ├── contact.html
    │   ├── fonts
    │   │   ├── atkinson-hyperlegible-latin-400-italic.woff2
    │   │   ├── atkinson-hyperlegible-latin-400-normal.woff2
    │   │   ├── atkinson-hyperlegible-latin-700-italic.woff2
    │   │   └── atkinson-hyperlegible-latin-700-normal.woff2
    │   ├── fonts.css
    │   └── lecture.scss
    └── TO-READ
        ├── 00_intro_machine_learning.html
        ├── 00_intro_machine_learning.pdf
        ├── 01_linear_regression.html
        ├── 01_linear_regression.pdf
        ├── 02_logistic_regression.html
        ├── 02_logistic_regression.pdf
        ├── 03_overfitting_regularization.html
        ├── 03_overfitting_regularization.pdf
        ├── 04_support_vector_machines.html
        ├── 04_support_vector_machines.pdf
        ├── 05_appendix_matrix_calculus.html
        ├── 05_appendix_matrix_calculus.pdf
        ├── 05_neural_networks.html
        ├── 05_neural_networks.pdf
        ├── 06_pytorch.html
        ├── 06_pytorch.pdf
        ├── 07_convolutional_neural_networks.html
        ├── 07_convolutional_neural_networks.pdf
        ├── 08_recurrent_neural_networks.html
        └── 08_recurrent_neural_networks.pdf

10 directories, 57 files
```
