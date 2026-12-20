# Sign Language Recognition

Recognize 11 isolated signs from a webcam and assemble them into text. This is a local,
fixed-vocabulary classifier, not a translator for continuous sign language. The included model
tracks one hand and was trained on one person's recordings from a single session.

## Quick start on Windows

With the project environment installed, double-click [run.cmd](run.cmd) and choose **1** for the
webcam, **2** for a recorded demo, or **3** for the replay report. On a new computer, follow
[Setup](#setup) first. Webcam recognition uses the included classifier without retraining.
The demo and report need local recordings, which are **not included in Git**. To try them,
[record a session](#record-and-train) for one or more signs. You can skip the training step.

From PowerShell in the project folder, the same modes are:

```powershell
.\run.cmd live
.\run.cmd demo
.\run.cmd report
```

For live recognition, face the camera with your head, chest and hands in view. Perform one sign
over about two seconds. Press **Space** when the word in brackets is correct. Lower your hand
for about half a second before repeating a word. Press **Q** to exit and print the text.

The demo plays the middle recording of each available sign once, draws the stored hand landmarks
and adds stable predictions automatically. The recording name at the top is the expected sign;
the prediction below comes from the model. Demo and report do not use the webcam.

## Recognition pipeline

1. **Webcam input**: OpenCV captures live video.
2. **Hand detection**: MediaPipe finds 21 landmarks on the hand.
3. **Feature extraction**: each frame becomes 63 numbers (21 landmarks x x, y, z).
4. **Sequence processing**: landmarks are sampled 15 times a second; the latest 30 samples (2 seconds)
   form one sequence of shape `(30, 63)`.
5. **Sign classification**: an LSTM predicts the sign.
6. **Text output**: recognised signs are joined into a line of text on screen.

Signs: `HELLO`, `THANK_YOU`, `YES`, `NO`, `HELP`, `PLEASE`, `SORRY`, `STOP`, `HOW`, `ARE`, `YOU`
(edit `ACTIONS` in [config.py](config.py) to change them).

## Project structure

```
dataset/<SIGN>/<signer>_<date-time>/<n>.npy   recorded samples, each of shape (30, 63)
models/sign_language_lstm.keras               trained classifier (created by src.train)
models/sign_language_lstm.json                matching sign order, sample rate and input shape
models/hand_landmarker.task                   MediaPipe hand model (downloaded on first run)
src/webcam.py                                 camera wrapper (mirrored frames)
src/hand_tracking.py                          MediaPipe hand landmarks -> 63-value keypoint vector
src/data_collection.py                        record one session of samples
src/preprocessing.py                          keypoint normalisation, dataset loading, train/test split
src/train.py                                  build, train and save the LSTM
src/prediction.py                             live recognition and recorded demo
src/evaluate.py                               offline recording replay report
src/text_builder.py                           turns per-frame predictions into text
tests/test_recognition.py                     camera-free regression tests
run.cmd                                       Windows launcher
config.py                                     all settings
```

## Setup

Use Python 3.12. Only live recognition, recording and the camera checks require a webcam.
From the project root, run:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Keep the classifier and its matching JSON file together in `models/`. The first use of the
tracker needs internet access to download the MediaPipe hand model. Camera frames stay local;
the recorder saves landmark arrays, not video. Git ignores `dataset/` and the downloaded hand model.

## Evaluate the recordings

```powershell
.venv\Scripts\python.exe -m src.prediction --demo
.venv\Scripts\python.exe -m src.evaluate
.venv\Scripts\python.exe -m src.evaluate --session YOUR_SESSION_FOLDER
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Window** counts the top label on each entire take. **Text** counts takes that emit exactly
one correct word when streamed from rest. **Missed** means no word; **Wrong** includes extra
words. On the original 330 local takes, the supplied model matched 328 full windows and emitted 323
correct words, with six misses and one wrong word.

These are replay results on familiar data, not accuracy on a new signer. To check the existing
model independently, record another complete session, run `src.preprocessing` to find its folder
name, then pass that name to `src.evaluate --session` **before** retraining.

## Record and train

Run everything from the project root, as modules (`-m`).

1. Check the camera and hand tracking (press `q` to close):

   ```powershell
   .venv\Scripts\python.exe -m src.webcam
   .venv\Scripts\python.exe -m src.hand_tracking
   ```

2. Record a session. Each sign waits for `Space`, then records 30 takes: a 2-second "Get ready"
   pause followed by a 2-second recording, each with a progress bar. `q` stops the session.

   ```powershell
   .venv\Scripts\python.exe -m src.data_collection --signer alice            # all signs
   .venv\Scripts\python.exe -m src.data_collection HELLO YES --signer alice  # only some
   ```

   The recorder saves whatever your hand does under the sign's name, so the model can only learn
   what you show it:

   - Perform the actual sign, with its movement, once per take while the red bar fills. Holding
     the same hand still for every sign gives the model nothing to tell the signs apart.
   - Sit far enough back that your head, chest and hands are all in the picture.
   - Look the signs up in an ASL video dictionary first if you are not sure of them.

   Every run is saved as its own session folder. Record at least two sessions that cover every
   sign, ideally with different people, hand positions and lighting. To discard a session, delete
   its folder under each sign.

3. Train. This prints the test accuracy and replaces both classifier files in `models/`.
  Back up the `.keras` and `.json` files together to keep the previous model.

   ```powershell
   .venv\Scripts\python.exe -m src.preprocessing   # optional: sample counts per sign and session
   .venv\Scripts\python.exe -m src.train
   ```

  Training prefers a separate signer for testing, then a separate session, with every sign
  represented on both sides. Otherwise it reserves the last 20% of each sign's takes in session
  and take-number order and warns that the result may be optimistic. Validation uses a separate
  portion of the shuffled training takes for each sign. Record enough examples of every sign
  for all three sets.

4. Run the app:

   ```powershell
   .venv\Scripts\python.exe -m src.prediction
   ```

   The window shows the webcam feed, the recognised sign with its confidence, and the text so
   far. A sign you hold steadily is offered in brackets after the text, for example `[HELLO?]`.

   | Button | Key | Action |
   |---|---|---|
   | Add word | `Space` or `Enter` | add the offered sign to the text |
   | Undo | `Backspace` | remove the last word |
   | Clear | `C` | clear the text |
   | Pause / Resume | `P` | stop or restart recognition (the video stays live) |
   | Quit | `Q` | close the app |

   Set `CONFIRM_WORDS = False` in [config.py](config.py) to add signs to the text automatically.

## How it works

- **Features**: each frame becomes 63 numbers, 21 landmarks x (x, y, z) for one hand. A frame with
  no visible hand is all zeros. The included model cannot see the second hand of two-handed signs
  such as `HELP`, `STOP` and `HOW`. To track both hands, archive the current dataset and model,
  set `MAX_HANDS = 2` (126 numbers per frame), record new takes and retrain.
- **Normalisation**: the landmarks are made relative to the wrist and divided by the hand's
  size, so the hand shape does not depend on the distance to the camera. The wrist keeps its
  position in the frame, so the movement of the hand is preserved.
- **Model**: two LSTM layers (64 units), dropout, a dense layer and a softmax over the signs.
- **Prediction**: a 30-sample window starts with zeros. Classification begins after 15 visible
  hand samples. The app averages up to five predictions and requires at least 80% confidence.
- **Text**: four stable predictions offer a word. Up to two missing samples are tolerated without
  counting as predictions. Six missing samples clear the window so a sign can be repeated.
  Pause keeps confirmed and pending words. Clear also discards the in-progress gesture.

## Adding a sign

Add its name to `ACTIONS` in [config.py](config.py), record it with `src.data_collection <NAME>`,
then retrain. The app checks the exact label order, sequence length, feature count and sample
rate against the model's JSON file. Re-record after changing the sampling rate or input shape.

## Tips

- Record with the lighting, distance and background you will use for recognition, and vary the
  position and speed of the sign a little between takes.
- If the wrong camera opens, change `CAMERA_INDEX` in [config.py](config.py).
- If signs are accepted too eagerly or too slowly, adjust `CONFIDENCE_THRESHOLD`, `SMOOTHING_FRAMES`
  and `STABLE_FRAMES`.
