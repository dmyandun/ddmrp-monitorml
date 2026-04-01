"""
Cliente Supabase compartido para todos los modulos.
Usa la service_role key para acceso completo (RLS bypasseado).
"""
import os
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

_client: Client | None = None


def get_client() -> Client:
    """Retorna instancia singleton del cliente Supabase."""
    global _client
    if _client is None:
        url = os.environ["SUPABASE_URL"]
        key = os.environ["SUPABASE_SERVICE_KEY"]
        _client = create_client(url, key)
    return _client
