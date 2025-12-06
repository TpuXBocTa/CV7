import os
import argparse
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

IMG_WIDTH = 64
IMG_HEIGHT = 64
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-3

def create_generators(data_dir):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        color_mode="grayscale",
        shuffle=True,
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        color_mode="grayscale",
        shuffle=False,
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        color_mode="grayscale",
        shuffle=False,
    )
    return train_generator, val_generator, test_generator

def build_model():
    model = Sequential()
    model.add(
        Conv2D(
            32, (3, 3), activation="relu", input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)
        )
    )
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(64, (3, 3), activation="relu"))
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(128, (3, 3), activation="relu"))
    model.add(MaxPooling2D((2, 2)))

    model.add(Flatten())
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        loss="binary_crossentropy",
        optimizer=Adam(learning_rate=LR),
        metrics=["accuracy"],
    )
    return model

def train_model(data_dir, model_path="eye_state_model.h5"):
    train_gen, val_gen, test_gen = create_generators(data_dir)
    model = build_model()
    model.summary()

    steps_per_epoch = max(1, train_gen.samples // BATCH_SIZE)
    validation_steps = max(1, val_gen.samples // BATCH_SIZE)

    model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=val_gen,
        validation_steps=validation_steps,
    )

    test_loss, test_acc = model.evaluate(test_gen, verbose=1)
    print(f"Test loss: {test_loss:.4f}, test acc: {test_acc:.4f}")

    model.save(model_path)
    print(f"Model saved: {model_path}")

def preprocess_eye_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    return img

def predict_image(model_path, img_path):
    model = load_model(model_path)
    x = preprocess_eye_image(img_path)
    prob = model.predict(x)[0][0]

    label = "AWAKE" if prob < 0.2 else "SLEEPY"

def preprocess_eye_patch(eye_patch_gray):

    h, w = eye_patch_gray.shape

    cy1 = int(0.10 * h)
    cy2 = int(0.90 * h)
    cx1 = int(0.10 * w)
    cx2 = int(0.90 * w)
    eye_cropped = eye_patch_gray[cy1:cy2, cx1:cx2]

    eye_resized = cv2.resize(eye_cropped, (IMG_WIDTH, IMG_HEIGHT))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eye_eq = clahe.apply(eye_resized)

    eye_norm = eye_eq.astype("float32") / 255.0
    eye_norm = np.expand_dims(eye_norm, axis=-1)
    eye_norm = np.expand_dims(eye_norm, axis=0)
    return eye_norm

def webcam_demo(model_path):

    model = load_model(model_path)

    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(face_cascade_path)

    cap = cv2.VideoCapture("test1.mp4")
    if not cap.isOpened():
        print("Failed to open test.mp4")
        return

    print("Press 'q' to exit")

    prev_bbox = None
    missing_frames = 0
    MAX_MISSING = 5

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        scale = 0.5
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )


        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])

            pad_x = int(0.10 * fw)
            pad_y = int(0.15 * fh)
            x = max(0, x - pad_x)
            y = max(0, y - pad_y)
            fw = min(w - x, fw + 2 * pad_x)
            fh = min(h - y, fh + 2 * pad_y)

            if prev_bbox is not None:
                alpha = 0.7
                px, py, pw, ph = prev_bbox
                x = int(alpha * px + (1 - alpha) * x)
                y = int(alpha * py + (1 - alpha) * y)
                fw = int(alpha * pw + (1 - alpha) * fw)
                fh = int(alpha * ph + (1 - alpha) * fh)

            bbox = (x, y, fw, fh)
            prev_bbox = bbox
            missing_frames = 0
        else:
            if prev_bbox is not None and missing_frames < MAX_MISSING:
                bbox = prev_bbox
                missing_frames += 1
            else:
                bbox = None
                prev_bbox = None

        overall_state = None
        overall_prob = None

        if bbox is not None:
            fx, fy, fw, fh = bbox
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 255, 0), 2)

            eye_y1 = int(fy + 0.28 * fh)
            eye_y2 = int(fy + 0.52 * fh)

            left_x1  = int(fx + 0.12 * fw)
            left_x2  = int(fx + 0.42 * fw)

            right_x1 = int(fx + 0.58 * fw)
            right_x2 = int(fx + 0.88 * fw)

            eye_y1 = max(0, eye_y1)
            eye_y2 = min(h, eye_y2)

            left_x1  = max(0, left_x1)
            left_x2  = min(w, left_x2)
            right_x1 = max(0, right_x1)
            right_x2 = min(w, right_x2)

            probs = []

            left_eye_gray = gray[eye_y1:eye_y2, left_x1:left_x2]
            if left_eye_gray.size > 0:
                cv2.rectangle(frame, (left_x1, eye_y1), (left_x2, eye_y2), (0, 255, 255), 2)

                x_left = preprocess_eye_patch(left_eye_gray)
                prob_sleepy_left = float(model.predict(x_left, verbose=0)[0][0])
                probs.append(prob_sleepy_left)

                THRESH = 0.2
                label_left = "AWAKE" if prob_sleepy_left < THRESH else "SLEEPY"
                color_left = (0, 255, 0) if label_left == "AWAKE" else (0, 0, 255)

                cv2.putText(
                    frame,
                    f"L: {label_left} ({prob_sleepy_left:.2f})",
                    (left_x1, eye_y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color_left,
                    2,
                )

            right_eye_gray = gray[eye_y1:eye_y2, right_x1:right_x2]
            if right_eye_gray.size > 0:
                cv2.rectangle(frame, (right_x1, eye_y1), (right_x2, eye_y2), (0, 255, 255), 2)

                x_right = preprocess_eye_patch(right_eye_gray)
                prob_sleepy_right = float(model.predict(x_right, verbose=0)[0][0])
                probs.append(prob_sleepy_right)

                THRESH = 0.2
                label_right = "AWAKE" if prob_sleepy_right < THRESH else "SLEEPY"
                color_right = (0, 255, 0) if label_right == "AWAKE" else (0, 0, 255)

                cv2.putText(
                    frame,
                    f"R: {label_right} ({prob_sleepy_right:.2f})",
                    (right_x1, eye_y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color_right,
                    2,
                )


            if probs:
                mean_prob = float(np.mean(probs))
                THRESH = 0.2
                overall_state = "OPERATOR AWAKE" if mean_prob < THRESH else "OPERATOR SLEEPY"
                overall_prob = mean_prob

        if overall_state is not None:
            overall_color = (0, 255, 0) if overall_state.endswith("AWAKE") else (0, 0, 255)
            cv2.putText(
                frame,
                f"{overall_state} ({overall_prob:.2f})",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                overall_color,
                2,
            )

        cv2.imshow("Eye state detection (UAV operator)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True,
                        choices=["train", "predict", "webcam"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--model_path", type=str,
                        default="eye_state_model.h5")
    parser.add_argument("--image", type=str,
                        help="predict")
    args = parser.parse_args()

    if args.mode == "train":
        train_model(args.data_dir, args.model_path)
    elif args.mode == "predict":
        predict_image(args.model_path, args.image)
    elif args.mode == "webcam":
        webcam_demo(args.model_path)

if __name__ == "__main__":
    main()
