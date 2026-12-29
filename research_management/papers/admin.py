
from django.contrib import admin
from .models import ResearchPaper


@admin.register(ResearchPaper)
class ResearchPaperAdmin(admin.ModelAdmin):

    list_display = (
        "title",
        "authors",
        "category",
        "publication_year",
        "created_at"
    )

    search_fields = (
        "title",
        "authors",
        "abstract"
    )

    list_filter = (
        "category",
        "publication_year",
        "created_at"
    )

    readonly_fields = (
        "created_at",
        "updated_at"
    )

    ordering = ("-created_at",)


admin.site.site_header = "BioMedAI Research Administration"

admin.site.site_title = "BioMedAI Research Portal"

admin.site.index_title = "Biomedical Research Management System"
