import cv2 

model_path = "face_detection_yunet_2023mar.onnx"
face_detector = cv2.FaceDetectorYN.create(
  model= model_path,
  config = "",
  input_size = (640, 480),
  backend_id = cv2.dnn.DNN_BACKEND_OPENCV,
  target_id = cv2.dnn.DNN_TARGET_CPU
)

capture = cv2.VideoCapture(0)

if not capture.isOpened():
  print("Não foi possível conectar a câmera")
ok, frame = capture.read()

while ok:
  ok, frame = capture.read()
  if not ok or frame is None:
    print("Falha ao ler o quadro da câmera")
    break
  h, w, _ = frame.shape
  face_detector.setInputSize((w, h))
  print(face_detector)


  _, faces = face_detector.detect(frame)
  if faces is not None and len(faces) > 0:
    x, y, w, h = faces[0][:4].astype(int)
    cv2.rectangle(frame, (x,y), (x + w, y+h), (0, 255, 0), 2)
    
  cv2.imshow("câmera", frame)

  key = cv2.waitKey(5)
  if key == 27:
    break
  cv2.imwrite("foto.jpg", frame)



