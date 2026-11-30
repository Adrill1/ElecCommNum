import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ---------- 1. Paramètres ----------
fe = 1e6
BW = 20e3
SF = 7
M = 2**SF                      # 128 chips par symbole
Tsymb = M / BW                 # 6,4 ms
Ns = int(round(fe * Tsymb))    # 6400 échantillons par symbole
fc = [15e3, 40e3, 65e3, 90e3]  # f0, f1, f2, f3
NB_PORTEUSES = len(fc)


# ---------- 2. Lecture du fichier image -> flot binaire ----------
def lire_bits(nom_fichier):
    with open(nom_fichier, "rb") as f:
        data = f.read()
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    return bits, len(data)


# ---------- 3. Logique S/P ----------
def serie_parallele(bits):
    bloc = SF * NB_PORTEUSES                      # 28 bits = 1 symbole sur chaque porteuse
    reste = len(bits) % bloc
    if reste != 0:
        bits = np.concatenate([bits, np.zeros(bloc - reste, dtype=np.uint8)])
    paquets = bits.reshape(-1, SF)                # paquets de 7 bits
    poids = 2 ** np.arange(SF - 1, -1, -1)        # MSB en premier
    symboles = paquets @ poids                    # entiers 0..127
    S = symboles.reshape(-1, NB_PORTEUSES).T      # ligne p = symboles de la porteuse p
    return S


# ---------- 4. Modulateur CSS ----------
def chirp_base(k):
    """Chirp montant en bande de base, décalé circulairement de k chips."""
    n = np.arange(Ns)
    f_inst = -BW / 2 + BW * ((n / Ns + k / M) % 1.0)   # balayage -BW/2 -> +BW/2, repli à la valeur k
    phase = 2 * np.pi * np.cumsum(f_inst) / fe
    return np.exp(1j * phase)


def modulateur_css(symboles, f0):
    """Concatène les chirps des symboles puis transpose autour de f0."""
    bb = np.concatenate([chirp_base(k) for k in symboles])
    t = np.arange(len(bb)) / fe
    return bb * np.exp(2j * np.pi * f0 * t)


# ---------- 5. Somme ----------
def emetteur(nom_fichier):
    bits, nb_octets = lire_bits(nom_fichier)
    S = serie_parallele(bits)
    x_porteuses = [modulateur_css(S[p], fc[p]) for p in range(NB_PORTEUSES)]
    x = np.sum(x_porteuses, axis=0)
    return x, x_porteuses, S, bits, nb_octets


# ---------- 6. Tracés ----------
def tracer(x, x_porteuses, S, nb_symb_affiches=3):
    t = np.arange(len(x)) / fe
    n_aff = nb_symb_affiches * Ns

    fig, axs = plt.subplots(NB_PORTEUSES + 1, 1, figsize=(11, 9), sharex=True)
    for p in range(NB_PORTEUSES):
        axs[p].plot(t[:n_aff] * 1e3, x_porteuses[p][:n_aff].real, lw=0.6)
        axs[p].set_ylabel(f"Re(x{p})")
        axs[p].set_title(f"Porteuse f{p} = {fc[p]/1e3:.0f} kHz, symboles {S[p][:nb_symb_affiches]}", fontsize=9)
    axs[-1].plot(t[:n_aff] * 1e3, x[:n_aff].real, lw=0.6, color="k")
    axs[-1].set_ylabel("Re(Σ)")
    axs[-1].set_xlabel("t (ms)")
    for k in range(1, nb_symb_affiches):
        for a in axs:
            a.axvline(k * Tsymb * 1e3, color="r", ls="--", lw=0.8)
    fig.suptitle("Signaux temporels (partie réelle)")
    fig.tight_layout()

    # Un seul symbole, zoom, pour voir le chirp
    fig, ax = plt.subplots(figsize=(11, 3))
    zoom = int(0.5e-3 * fe)
    ax.plot(t[:zoom] * 1e3, x_porteuses[0][:zoom].real, label="Re")
    ax.plot(t[:zoom] * 1e3, x_porteuses[0][:zoom].imag, label="Im")
    ax.set_xlabel("t (ms)")
    ax.set_title("Zoom porteuse f0 (0,5 ms) : voies I et Q")
    ax.legend()
    fig.tight_layout()

    # Spectre (FFT) du signal somme et de chaque porteuse
    N = len(x)
    f = np.fft.fftshift(np.fft.fftfreq(N, 1 / fe))
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for p in range(NB_PORTEUSES):
        Xp = np.fft.fftshift(np.fft.fft(x_porteuses[p])) / N
        axs[0].plot(f / 1e3, 20 * np.log10(np.abs(Xp) + 1e-12), lw=0.4, label=f"f{p} = {fc[p]/1e3:.0f} kHz")
    X = np.fft.fftshift(np.fft.fft(x)) / N
    axs[1].plot(f / 1e3, 20 * np.log10(np.abs(X) + 1e-12), lw=0.4, color="k")
    for a in axs:
        for lo, hi in [(5, 25), (30, 50), (55, 75), (80, 100)]:
            a.axvspan(lo, hi, color="g", alpha=0.08)
        a.set_ylim(-100, -10)
        a.set_ylabel("|X(f)| (dB)")
    axs[0].set_title("Spectre de chaque sous-porteuse")
    axs[0].legend(loc="upper right", fontsize=8)
    axs[1].set_title("Spectre du signal somme Σ")
    axs[1].set_xlim(-20, 120)
    axs[1].set_xlabel("f (kHz)")
    fig.tight_layout()

    # Spectrogramme du signal somme
    n_spec = min(len(x), 6 * Ns)
    fs_, ts_, Sxx = signal.spectrogram(x[:n_spec], fs=fe, window="hann", nperseg=512, noverlap=448,
                                       nfft=2048, return_onesided=False)
    fs_ = np.fft.fftshift(fs_)
    Sxx = np.fft.fftshift(Sxx, axes=0)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.pcolormesh(ts_ * 1e3, fs_ / 1e3, 10 * np.log10(Sxx + 1e-15), shading="auto", cmap="viridis")
    for k in range(1, 6):
        ax.axvline(k * Tsymb * 1e3, color="w", ls="--", lw=0.8)
    ax.set_ylim(0, 110)
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("f (kHz)")
    ax.set_title("Spectrogramme du signal somme (6 premiers symboles)")
    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    nom = sys.argv[1] if len(sys.argv) > 1 else "imageS.bmp"
    x, x_porteuses, S, bits, nb_octets = emetteur(nom)
    print(f"{nb_octets} octets -> {len(bits)} bits")
    print(f"Symboles par porteuse : {S.shape[1]}  (Tsymb = {Tsymb*1e3:.1f} ms, Ns = {Ns})")
    print(f"Signal émis : {len(x)} échantillons complexes, durée {len(x)/fe:.3f} s")
    print("Premiers symboles par porteuse :")
    for p in range(NB_PORTEUSES):
        print(f"  f{p} = {fc[p]/1e3:.0f} kHz : {S[p][:8]}")
    tracer(x, x_porteuses, S)
