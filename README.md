# Scientific Python Showcase
![Tests](https://github.com/Daniel-Jervis/scientific-python-showcase/actions/workflows/tests.yml/badge.svg)

The majority of my Python work is proprietary. However, this repository showcases two Python tools developed over my professional and academic career. I have chosen work from early in my Python journey alongside a project written four years later to demonstrate the improvement in code quality.

Note that no installation instructions or example input files are provided for this repository, as it is only meant as an online showcase.

## Underwater Pulse Analyser
A Streamlit tool for detecting impulsive events underwater within large `.wav` file sets and visualising the relevant data. Originally developed to assist with hydrophone data analysis, and independently reimplemented after it became obsolete. Could be adjusted for airborne sound. There are tests included in `test_data_tool.py` which validate functions used by the tool. The following screenshots are based on two sets of hand-generated synthetic data for demonstration purposes. The first set spells my name in the pulse timeline, while the second has realistic values!

<p align="center">
  <img src="underwater-pulse-analyser/screenshot_1.png" width="820" alt="Main interface of the Underwater Pulse Analyser, with hydrophone configuration, summary metrics, and the pulse timeline">
</p>

<p align="center"><em>Main interface. Sidebar for hydrophone configuration. The pulse timeline plots any selected metric against time, and supports box selection to mark outliers.</em></p>

<p align="center">
  <img src="underwater-pulse-analyser/screenshot_2.png" width="820" alt="Analysis views, with a waveform preview, a mean one-third octave spectrum, and a metric histogram">
</p>

<p align="center"><em>Analysis views. The waveform preview shows the T90 window for a single pulse. The lower plots provide more detail.</em></p>

## University Project
Elements of my undergraduate dissertation project at the University of Plymouth, 2022. It examines the double pendulum as an example of a chaotic dynamical system.

The file `project_code.py` is the full script that I submitted with the report. It is a cell-based script for an interactive window which derives the equations of motion with SymPy, solves them numerically, and produces plots for the report. The script is messy and does not represent how I would tackle the same problem today, but is worthwhile to examine my progression. I kept the original comments to my supervisor in place.

<p align="center">
  <img src="university-project/poster_preview.png" width="800" alt="Conference poster titled Dynamical Systems and Chaos: The Double Pendulum">
</p>

<p align="center"><em>Project poster which summarises the 50-page report.</em></p>

<p align="center">
  <img src="university-project/double_pendulum_animation.gif" width="800" alt="Animation of two double pendulums that start at almost identical angles">
</p>

<p align="center"><em>Two double pendulums with almost identical starting angles, displaying sensitive dependence on initial conditions.</em></p>
