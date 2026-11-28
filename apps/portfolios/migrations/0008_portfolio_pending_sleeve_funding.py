from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("portfolios", "0007_allocation_change_status"),
    ]

    operations = [
        migrations.AddField(
            model_name="portfolio",
            name="pending_sleeve_funding",
            field=models.JSONField(blank=True, default=dict),
        ),
    ]
