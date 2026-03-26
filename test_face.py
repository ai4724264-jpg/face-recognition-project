import os
import face_recognition

print("Running file:", __file__)
print("Current folder:", os.getcwd())

image = face_recognition.load_image_file(r"tests\test_images\biden.jpg")

print("Shape:", image.shape)
print("Dtype:", image.dtype)

face_locations = face_recognition.face_locations(image)

print("Faces found:", len(face_locations))
print("Locations:", face_locations)