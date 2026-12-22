# Exoplanet finder

A deep learning pipeline that reads NASA Kepler light curves and separates real exoplanet transits from false positives such as eclipsing binary stars.

Try the demo online: [exoplanet-finder on Streamlit](https://exoplanet-finder-emwyeu24cx94qrat5efxka.streamlit.app)

When a planet passes in front of its star, the star's brightness drops by a tiny amount. But many other things produce similar dips, for example two stars eclipsing each other. This project builds a 1D convolutional neural network that learns to tell them apart, following the approach Google researchers used to discover Kepler-90i, the eighth planet in its system (Shallue & Vanderburg, 2018).

## Results

Dataset: 7,549 candidates on 6,639 stars (99.5% of the KOI table). The test set below is 1,138 candidates from stars the model never saw.

| Metric (held-out test set, split by star) | Score |
|---|---|
| ROC-AUC | 0.97 |
| PR-AUC | 0.937 |
| Accuracy | 0.89 |
| Planet recall | 0.95 |
| Planet precision | 0.79 |

The model is tuned to catch planets: it finds 95% of real planets, at the cost of about 1 in 5 of its "planet" calls being false positives.

### Kepler-90 demo

Kepler-90 was left out of training completely. The model scores all 7 previously known planets as planets:

| Planet | Period (days) | Planet score |
|---|---|---|
| Kepler-90 b | 7.01 | 0.961 |
| Kepler-90 c | 8.72 | 0.982 |
| Kepler-90 d | 59.74 | 0.997 |
| Kepler-90 e | 91.94 | 0.997 |
| Kepler-90 f | 124.92 | 0.974 |
| Kepler-90 g | 210.60 | 0.990 |
| Kepler-90 h | 331.60 | 0.981 |
| Kepler-90 i | 14.45 | 0.163 |

The model misses Kepler-90i. Its transit is only about 90 parts per million deep, far shallower than most training examples. The dip is visible in the local view at the correct time, but it is buried in noise, and the model reads it as a likely false positive.

![Kepler-90i views](kepler90i_views.png)

Shallue & Vanderburg recovered Kepler-90i using a larger training set and an ensemble of models. Weak, low signal-to-noise planets like it are the main target for future work.

The figure below shows what the model reads for a confirmed planet and for a false positive:

![Example views](example_views.png)

## How it works

1. Start from about 7,600 Kepler Objects of Interest from the NASA Exoplanet Archive, labelled `CONFIRMED` (planet) or `FALSE POSITIVE`.
2. Download the full Kepler long-cadence light curve for each star from MAST.
3. Clean it: stitch the quarters together, remove slow stellar variability (detrending), clip outliers, and hide the transits of other known planets on the same star.
4. Fold the light curve on each candidate's orbital period and bin it into two views. The global view (201 bins) covers the whole orbit and shows things like secondary eclipses. The local view (101 bins) zooms in on the transit and shows the dip's shape.
5. A two-branch 1D CNN reads both views and outputs the probability that the signal is a real planet.

### Model

- Global branch: 4 convolutional blocks (16 → 128 filters)
- Local branch: 2 convolutional blocks (16 → 32 filters)
- Joined and fed through 3 dense layers with dropout, then a sigmoid output
- About 439k parameters, trained with class weights and mirror-image augmentation

### Avoiding data leakage

- Train, validation and test sets are split by star, so no star appears in more than one set.
- The test set (15% of stars) is fixed by star ID and was never used for tuning.
- Kepler-90 is excluded from all training, for a fair final demo.

## Project structure

```
pipeline.py               # shared functions: detrending, folding, binning, masking, normalization
build_views.py            # downloads light curves from MAST and builds the training views
01_build_dataset.ipynb    # fetches the KOI labels
02_train_model.ipynb      # trains, evaluates, and runs the Kepler-90 demo
exoplanet.ipynb           # earlier work: the Kaggle baseline, then the first KOI download experiments
koi_labels.csv            # labels from the NASA Exoplanet Archive
```

`exoplanet.ipynb` needs `exoTrain.csv` and `exoTest.csv` from the "Exoplanet Hunting in Deep Space" (Kepler labelled time series) dataset on Kaggle. They aren't in this repository, because `exoTrain.csv` is over GitHub's 100 MB file limit.

## How to run

```bash
pip install lightkurve astroquery tensorflow scikit-learn pandas numpy matplotlib
```

1. Run `01_build_dataset.ipynb` to fetch the labels, then run `python build_views.py` in a terminal to download the data and build the views. This took about 24 hours on a laptop, but can be stopped and resumed.
2. Run `02_train_model.ipynb` to train and evaluate.

## Problems I ran into

### Starting from the wrong dataset

I first trained on the popular Kaggle exoplanet dataset, but it has only 37 planet stars out of 5,087, and its labels only say whether a star has a planet. It can't teach a model to recognise eclipsing binaries or other false positives. So I switched to building my own dataset from NASA's Kepler Objects of Interest, where every candidate is labelled as a confirmed planet or a false positive.

### Corrupted downloads

My first parallel download run left some light-curve files cut off partway through, and they broke the processing silently. I wrote a check that found the damaged files and removed every view built from them. Then I changed the pipeline so each star downloads into its own temporary folder, so parallel downloads can't interfere with each other.

### Slow and unreliable downloads

Each star needs about 17 separate files from MAST, and the archive's speed varies a lot. Some downloads went on forever and froze the whole run. I added a time limit of 60 seconds to every connection, automatic retries, and a design where any finished star is skipped on restart, so the download can be stopped and resumed safely over several days.

### Data leakage between training and test sets

Some stars have several candidates. If I split by candidate, the same star could appear in both training and testing, and the scores would be too optimistic. I split by star instead, and fixed the test set by star ID so it stays the same as more data arrives.

### Other planets getting in the way

On stars with several planets, folding the light curve on one planet's orbit also smears the other planets' dips into the view. Before building each candidate's views, I hide the transits of every other known candidate on the same star.

### Augmentation that would have broken the data

For the Kaggle model I augmented by shifting light curves in time. That would ruin folded views, where the transit must stay in the centre. For this model I only use mirror-image augmentation, which keeps the transit centred.

### Very different signal sizes

Eclipsing binaries can make dips 100 times deeper than planets do. I normalise every view so its deepest point is -1. Every dip then has the same depth, so the model has to learn from the dip's shape.

### A library function that crashed on real data

lightkurve's built-in detrending failed with an array-shape error on thousands of stars. I replaced it with my own detrending: a median filter applied to each continuous stretch of data, with the transit hidden so it isn't smoothed away. My first outlier clipping also deleted the deep eclipses of eclipsing binaries, which are exactly the signals the model needs to learn from, so I changed it to remove only upward outliers.

### Getting rate-limited by the server

With 8 parallel downloads, MAST started returning broken files and closing connections, and more than 1,000 stars failed. I dropped to 5 parallel downloads, checked that every file is a valid FITS file before using it, and added retries that wait longer after each failure. The full run then finished with only 1 failed star out of 6,640.

### Not throwing away hours of downloading

Downloading takes days, but processing takes seconds. I save every star's cleaned light curve, so I can rebuild the dataset with different settings without downloading anything again.

## Credits

- Light curves: [MAST](https://archive.stsci.edu/), Mikulski Archive for Space Telescopes
- Labels: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- Method: Shallue, C. J. & Vanderburg, A. (2018). *Identifying Exoplanets with Deep Learning*. The Astronomical Journal, 155(2), 94.
- Tools: lightkurve, astroquery, TensorFlow
