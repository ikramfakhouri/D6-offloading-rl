"""Lien réseau entre le dispositif et un serveur distant (package Edge–Cloud Infrastructure)."""


class NetworkLink:
    def __init__(self, bandwidth: float, latency: float, packet_loss: float = 0.0):
        if bandwidth <= 0:
            raise ValueError("bandwidth doit être > 0 (Mbit/s)")
        if latency < 0:
            raise ValueError("latency doit être >= 0 (s)")
        if not 0.0 <= packet_loss < 1.0:
            raise ValueError("packet_loss doit être dans [0, 1[")
        self.bandwidth = bandwidth      # Mbit/s
        self.latency = latency          # s
        self.packet_loss = packet_loss  # fraction de paquets perdus (0.02 = 2 %)

    def get_network_delay(self) -> float:
        """Délai fixe du lien (s)."""
        return self.latency

    def calculate_transfer_time(self, size: float) -> float:
        """Temps pour transférer `size` Mbit (s).

        Les paquets perdus sont retransmis : en moyenne il faut envoyer
        size / (1 - packet_loss) Mbit. Le calcul reste déterministe,
        ce qui garantit la reproductibilité.
        """
        effective_bandwidth = self.bandwidth * (1.0 - self.packet_loss)
        return size / effective_bandwidth + self.latency