import cv2
import mediapipe as mp
import math

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Start webcam capture
cap = cv2.VideoCapture(0)

# Check if the webcam is opened correctly
if not cap.isOpened():
    print("Error: Unable to access the camera.")
    exit()

# Set frame width and height (optional, based on your webcam resolution)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Width
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # Height

# Initialize the MediaPipe Hands solution
with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, image = cap.read()  # Capture frame-by-frame
        if not ret:
            print("Failed to capture image.")
            break

        # Flip the image horizontally for a selfie view
        image = cv2.flip(image, 1)

        # Convert the BGR image to RGB for MediaPipe processing
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        # Function to calculate distance between two landmarks
        def calculate_distance(landmark1, landmark2):
            return math.sqrt((landmark1.x - landmark2.x) ** 2 + (landmark1.y - landmark2.y) ** 2)

        # Define gesture detection functions
        def is_fist(landmarks):
            thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
            thumb_ip = landmarks[mp_hands.HandLandmark.THUMB_IP]
            index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
            pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]

            thumb_curl = calculate_distance(thumb_tip, thumb_ip) < 0.05
            other_fingers_curl = all(
                calculate_distance(tip, landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_DIP]) < 0.05
                for tip in [index_tip, middle_tip, ring_tip, pinky_tip]
            )
            return thumb_curl and other_fingers_curl

 

        def is_good_luck(landmarks):
            thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
            pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]

            # Thumb and index extended, other fingers curled
            if (thumb_tip.y < index_tip.y and
                middle_tip.y > index_tip.y and
                ring_tip.y > index_tip.y and
                pinky_tip.y > index_tip.y):
                return True
            return False

        def is_shaka(landmarks):
            thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
            pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]
            index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]

            # Thumb and pinky extended, other fingers curled
            if (thumb_tip.y < pinky_tip.y and
                index_tip.y > pinky_tip.y and
                middle_tip.y > pinky_tip.y and
                ring_tip.y > pinky_tip.y):
                return True
            return False

        def is_call_me(landmarks):
            thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
            pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]
            index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]

            # Similar to Shaka, thumb and pinky extended, others curled
            if (thumb_tip.y < pinky_tip.y and
                index_tip.y > pinky_tip.y and
                middle_tip.y > pinky_tip.y and
                ring_tip.y > pinky_tip.y):
                return True
            return False

        def is_ok(landmarks):
            thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
            pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]

            # Thumb and index finger forming a circle
            if (calculate_distance(thumb_tip, index_tip) < 0.05 and
                middle_tip.y > thumb_tip.y and
                ring_tip.y > thumb_tip.y and
                pinky_tip.y > thumb_tip.y):
                return True
            return False

        # Check if hands are detected and then check for gestures
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                normalized_landmarks = hand_landmarks.landmark

                # Check for gestures
                if is_fist(normalized_landmarks):
                    cv2.putText(image, "Gesture: Fist", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                
    
                elif is_good_luck(normalized_landmarks):
                    cv2.putText(image, "Gesture: Good Luck", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                elif is_shaka(normalized_landmarks):
                    cv2.putText(image, "Gesture: Shaka", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                elif is_call_me(normalized_landmarks):
                    cv2.putText(image, "Gesture: Call Me", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                elif is_ok(normalized_landmarks):
                    cv2.putText(image, "Gesture: Ok", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

                # Draw landmarks and connections
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        # Display the image with hand landmarks and connections
        cv2.imshow("Webcam Feed with Hand Tracking", image)

        # Exit if ESC key is pressed
        if cv2.waitKey(1) & 0xFF == 27:  # 27 is the ESC key
            break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()














               

               


