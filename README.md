# AcoustiGuard
Detects abnormal sound in an industrial fan from audio, using a convolutional autoencoder (CAE) and a loudness feature.

## Method
1. Audio (first microphone, 16 kHz) is turned into a log-mel spectrogram (128 bands).
2. A CNN autoencoder is trained on **normal recordings only**, using 128 x 64 patches.
3. The reconstruction residual in each mel band is compared with that of normal training files (Mahalanobis distance).
4. The final score is 75% CAE distance and 25% loudness (log distance and RMS, each standardised on normal validation files).
5. The loudness share and the threshold are chosen on validation data, which includes abnormal files.

## Data
Fan `id_00`: 1011 normal and 407 abnormal 10-second recordings, from the [MIMII dataset](https://zenodo.org/records/3384388) (CC BY-SA 4.0). The audio is not included here.

| Set | Normal | Abnormal |
|---|---|---|
| Train | 707 | 0 |
| Validation | 152 | 204 |
| Test | 152 | 203 |

## Results (test set)
| Score | ROC-AUC |
|---|---|
| Loudness only | 0.701 |
| CAE only | 0.664 |
| **CAE + loudness** | **0.755** |

At the chosen threshold: accuracy 67.3%, 52% of faults detected (106 of 203), 12.5% false alarms (19 of 152).

## Limitations
- About half of the faults are missed, so "normal" does not guarantee a healthy fan.
- Trained on one fan; other machines or recording setups need new data.
- The score uses loudness, so a different microphone gain or distance can change the result.
- The scoring method was improved after seeing earlier test results, so the test figures may be a little optimistic.

## Run
```
pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```
To retrain, put audio in `data/raw/id_00/normal` and `data/raw/id_00/abnormal`, then:
```
python -m src.train
python -m src.evaluate
```

## Future work
Use all 8 microphones, compare with a supervised CNN, and test on more machines.
