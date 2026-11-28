import django.utils.timezone
from django.db import migrations, models
from django.db.models import Q


def backfill_status(apps, schema_editor):
    AllocationChange = apps.get_model("portfolios", "AllocationChange")
    AllocationChange.objects.filter(applied=True).update(status="applied")
    # Los registros historicos sin aplicar nunca tuvieron efecto: se cierran como cancelados.
    AllocationChange.objects.filter(applied=False).update(status="cancelled")


class Migration(migrations.Migration):
    """AllocationChange deja de ser ImmutableModel: pasa a tener estado (pending/applied/...)."""

    dependencies = [
        ("portfolios", "0006_cash_sweep_fields"),
    ]

    operations = [
        migrations.AddField(
            model_name="allocationchange",
            name="updated_at",
            field=models.DateTimeField(auto_now=True),
        ),
        migrations.AlterField(
            model_name="allocationchange",
            name="created_at",
            field=models.DateTimeField(auto_now_add=True, db_index=True),
        ),
        migrations.AddField(
            model_name="allocationchange",
            name="apply_mode",
            field=models.CharField(
                choices=[("next_session", "Next session"), ("next_rebalance", "Next portfolio rebalance")],
                default="next_session", max_length=16,
            ),
        ),
        migrations.AddField(
            model_name="allocationchange",
            name="status",
            field=models.CharField(
                choices=[("pending", "Pending"), ("applied", "Applied"),
                         ("superseded", "Superseded by a newer change"), ("cancelled", "Cancelled")],
                db_index=True, default="pending", max_length=16,
            ),
        ),
        migrations.AddField(
            model_name="allocationchange",
            name="resolved_at",
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.RunPython(backfill_status, migrations.RunPython.noop),
        migrations.AddConstraint(
            model_name="allocationchange",
            constraint=models.UniqueConstraint(
                condition=Q(status="pending"), fields=("portfolio", "strategy"),
                name="one_pending_allocation_change_per_strategy",
            ),
        ),
    ]
