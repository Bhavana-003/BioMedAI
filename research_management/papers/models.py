
from django.db import models


class ResearchPaper(models.Model):

    CATEGORY_CHOICES = [
        ("AI", "Artificial Intelligence"),
        ("ML", "Machine Learning"),
        ("DL", "Deep Learning"),
        ("BC", "Breast Cancer Research"),
        ("BI", "Biomedical Informatics"),
        ("OTHER", "Other"),
    ]

    title = models.CharField(max_length=300)

    authors = models.CharField(max_length=300)

    abstract = models.TextField()

    category = models.CharField(
        max_length=20,
        choices=CATEGORY_CHOICES,
        default="OTHER"
    )

    publication_year = models.PositiveIntegerField()

    source_url = models.URLField(
        blank=True,
        max_length=500
    )

    created_at = models.DateTimeField(
        auto_now_add=True
    )

    updated_at = models.DateTimeField(
        auto_now=True
    )

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Research Paper"
        verbose_name_plural = "Research Papers"

    def __str__(self):
        return self.title
