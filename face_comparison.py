import face_recognition

known_image = face_recognition.load_image_file(r"tests\test_images\biden.jpg")
unknown_image = face_recognition.load_image_file(r"tests\test_images\ella.jpg")

known_encoding = face_recognition.face_encodings(known_image)[0]
unknown_encoding = face_recognition.face_encodings(unknown_image)[0]

results = face_recognition.compare_faces([known_encoding], unknown_encoding)
distance = face_recognition.face_distance([known_encoding], unknown_encoding)

print("Match:", results[0])
print("Distance:", distance[0])