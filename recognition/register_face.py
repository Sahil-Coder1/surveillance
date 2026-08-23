import os
import cv2

from recognition.embedding_generator import EmbeddingGenerator
from recognition.faiss_manager import FaissManager


class FaceRegistrar:

    def __init__(self, faiss_manager: FaissManager):

        self.generator = EmbeddingGenerator()

        self.faiss = faiss_manager

    def register(

        self,

        student_id,

        name,

        department,

        year,

        image_folder,

    ):

        count = 0

        for image_name in os.listdir(image_folder):

            image_path = os.path.join(
                image_folder,
                image_name,
            )

            image = cv2.imread(image_path)

            if image is None:
                continue

            embedding = self.generator.generate(image)

            if embedding is None:
                continue

            self.faiss.add_embedding(

                embedding,

                student_id,

                name,

                department,

                year,

            )

            count += 1

        self.faiss.save()

        print(
            f"{count} embeddings registered for {name}"
        )