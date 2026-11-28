from rest_framework import serializers
from apps.brokers.models import BrokerAccount, BrokerCredential
from apps.brokers.providers.alpaca import test_alpaca_credentials


class BrokerAccountSerializer(serializers.ModelSerializer):
    class Meta:
        model = BrokerAccount
        fields = [
            "id", "portfolio", "provider", "environment",
            "execution_mode", "display_name", "broker_label",
            "external_account_id", "managed_capital", "order_policy", "trading_enabled",
            "created_at",
        ]
        read_only_fields = ["id", "created_at"]


class BrokerTestConnectionSerializer(serializers.Serializer):
    provider = serializers.ChoiceField(choices=["alpaca", "manual"], default="alpaca")
    environment = serializers.ChoiceField(choices=["paper", "live"], default="paper")
    api_key = serializers.CharField(required=False, allow_blank=True)
    secret_key = serializers.CharField(required=False, allow_blank=True)

    def validate(self, data):
        provider = data.get("provider")
        env = data.get("environment", "paper")
        api_key = data.get("api_key", "").strip()
        secret_key = data.get("secret_key", "").strip()

        if provider == "alpaca":
            if not api_key or not secret_key:
                raise serializers.ValidationError({"api_key": "API Key ID y Secret Key son obligatorios para Alpaca."})
            
            ping_res = test_alpaca_credentials(api_key, secret_key, env)
            if not ping_res.get("success"):
                raise serializers.ValidationError({"api_key": ping_res.get("error", "Error al conectar con Alpaca.")})
            
            data["alpaca_account"] = ping_res

        return data


class BrokerAccountCreateSerializer(serializers.Serializer):
    display_name = serializers.CharField(max_length=128)
    provider = serializers.ChoiceField(choices=BrokerAccount.PROVIDER_CHOICES, default="alpaca")
    environment = serializers.ChoiceField(choices=BrokerAccount.ENV_CHOICES, default="paper")
    broker_label = serializers.CharField(max_length=64, default="Alpaca")
    execution_mode = serializers.ChoiceField(choices=BrokerAccount.EXECUTION_MODE_CHOICES, default="auto")
    api_key = serializers.CharField(required=False, allow_blank=True)
    secret_key = serializers.CharField(required=False, allow_blank=True)
    # Flujo explícito para vincular una cuenta Alpaca DISTINTA de la que ya tenía el portafolio.
    change_account = serializers.BooleanField(required=False, default=False)

    def validate(self, data):
        provider = data.get("provider")
        env = data.get("environment", "paper")
        api_key = data.get("api_key", "").strip()
        secret_key = data.get("secret_key", "").strip()

        if provider == "alpaca":
            if not api_key or not secret_key:
                raise serializers.ValidationError({"api_key": "API Key ID y Secret Key son obligatorios para Alpaca."})

            ping_res = test_alpaca_credentials(api_key, secret_key, env)
            if not ping_res.get("success"):
                raise serializers.ValidationError({"api_key": ping_res.get("error", "Error de conexión con Alpaca.")})

            data["alpaca_account"] = ping_res

        return data

    def create_for_portfolio(self, portfolio, validated_data):
        """
        Vincula (o vuelve a vincular) la cuenta del broker al portafolio.

        - Primera vinculación: crea la cuenta y fija `paper_initial_capital` al equity del broker.
        - Misma cuenta (mismo `external_account_id`): reactiva el registro existente (conserva
          `created_at`, posiciones e historial), reemplaza la credencial en el mismo registro y no
          toca `paper_initial_capital`. Equivale a rotar la key.
        - Otra cuenta Alpaca: se rechaza con BrokerAccountMismatch salvo `change_account=True`; en ese
          caso la cuenta vieja se desactiva (sin borrar) y se crea una nueva, siempre que la vieja no
          tenga posiciones lógicas abiertas (no corresponderían a la cuenta nueva).
        """
        from django.db import transaction
        from apps.accounting.models import LogicalPosition
        from apps.brokers.services import (
            BrokerAccountMismatch, disconnect_broker_account, set_account_credential,
        )

        provider = validated_data.get("provider", "alpaca")
        env = validated_data.get("environment", "paper")
        api_key = validated_data.get("api_key", "").strip()
        secret_key = validated_data.get("secret_key", "").strip()
        alpaca_account = validated_data.get("alpaca_account", {})
        change_account = validated_data.get("change_account", False)

        external_id = alpaca_account.get("account_id") or alpaca_account.get("account_number") or ""
        portfolio_value = alpaca_account.get("portfolio_value") or alpaca_account.get("cash") or alpaca_account.get("buying_power")
        had_accounts = portfolio.broker_accounts.exists()

        existing = (
            portfolio.broker_accounts.filter(provider=provider)
            .order_by("-trading_enabled", "-id").first()
        )
        with transaction.atomic():
            if existing and existing.external_account_id and external_id and existing.external_account_id != external_id:
                if not change_account:
                    raise BrokerAccountMismatch(
                        f"La key pertenece a otra cuenta Alpaca ({external_id}); el portafolio está vinculado a "
                        f"{existing.external_account_id}. Para cambiar de cuenta envía change_account=true."
                    )
                if LogicalPosition.objects.filter(broker_account=existing).exclude(qty=0).exists():
                    raise ValueError(
                        "La cuenta actual tiene posiciones abiertas en la contabilidad. Liquídalas antes de "
                        "cambiar a otra cuenta Alpaca."
                    )
                if existing.trading_enabled:
                    disconnect_broker_account(existing)
                existing = None

            paused_by_disconnect = bool(
                existing and not existing.trading_enabled and (existing.order_policy or {}).get("paused_portfolio")
            )
            fields = {
                "environment": env,
                "execution_mode": validated_data.get("execution_mode", "auto"),
                "display_name": validated_data["display_name"],
                "broker_label": validated_data.get("broker_label", "Alpaca"),
                "external_account_id": external_id or (existing.external_account_id if existing else ""),
                "managed_capital": portfolio_value,
                "order_policy": {
                    "cash": alpaca_account.get("cash"),
                    "buying_power": alpaca_account.get("buying_power"),
                    "currency": alpaca_account.get("currency", "USD"),
                    "status": alpaca_account.get("status"),
                },
                "trading_enabled": True,
            }
            if existing:
                for k, v in fields.items():
                    setattr(existing, k, v)
                existing.save()
                account = existing
            else:
                account = BrokerAccount.objects.create(portfolio=portfolio, provider=provider, **fields)

            if api_key and secret_key:
                set_account_credential(account, api_key, secret_key, env)

            # Solo la primera vinculación fija el capital inicial: reconectar o rotar no reescribe la historia.
            if not had_accounts and portfolio_value and float(portfolio_value) > 0:
                portfolio.paper_initial_capital = portfolio_value
                portfolio.save(update_fields=["paper_initial_capital"])

            # Si al desvincular se pausó el portafolio, reconectar la misma cuenta lo reanuda.
            if paused_by_disconnect and not portfolio.trading_enabled:
                portfolio.trading_enabled = True
                portfolio.save(update_fields=["trading_enabled"])

            # Allocations sin cuenta, o apuntando a una cuenta ya desactivada, pasan a la activa.
            portfolio.allocations.filter(broker_account__isnull=True).update(broker_account=account)
            portfolio.allocations.filter(broker_account__trading_enabled=False).update(broker_account=account)

        return account
