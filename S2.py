from PIL import Image
import numpy as np
import sys
import matplotlib.pyplot as plt

# ---- Constantes de test ----
NB_CHIRP_PREAMBLE = 4
NB_ECH_RETARD = 3005
# ----------------------------

# ---- Constantes modulation ----
fe = 1e6
BW =20e3
SF= 7
M=2**SF
Tsymb=M/BW
fc = [15e3, 40e3, 65e3, 90e3] # f0, f1, f2, f3
# -------------------------------

# ---- Constantes calculées ----
NB_PORTEUSES = len(fc)
SAMPLES_PER_SYMBOL = int(round(fe * Tsymb))
bloc = SF * NB_PORTEUSES #28bits
# --------------------

file=open("imageS.bmp", "rb")
data=file.read()
print(len(data),"octets")

trame = "".join(format(octet, "08b") for octet in data)
print(len(trame),"bits")
print(trame[:len(trame)])

# Si la division de len(trame) n'est pas paire, alors le dernier bloc de 28 bit ne sera pas complet, 
# ce qui implique que
reste = len(trame) % bloc
if reste != 0:
    trame += "0" * (bloc - reste)

# paquets de 7 bits -> entiers de 0 à 127

symboles = []
for i in range(0,len(trame),SF):# i = 0, 7, 14, 21, ...
    paquet=trame[i:i+SF] #7 bits, ex. "0101100"
    k = int(paquet,2)## conversion binaire -> entier : 44
    symboles.append(k)
    print(paquet) #Pour afficher simplement les paquets de 7 bits
    #print(k)
print(len(symboles)/NB_PORTEUSES)
print(symboles)

# rangement en 4 lignes : la ligne p = symboles envoyés sur la porteuse p
S = []
for p in range(NB_PORTEUSES):
    S.append(symboles[p::NB_PORTEUSES])

print("Temps symb: " ,Tsymb)
print("Symboles par porteuse :", len(S[0]))

#file2=open("Imagerecu.bmp","wb")
#file2.write(data)

# 7bits par symbole soit 128 chip et Tsymb = 2𝑆𝐹/BW= 128/20 000=64 ms et symb = BW/2𝑆𝐹 ≈ 156,25 symboles/s


# ---------- 4. Modulateurs CSS ----------
# chirp d'un symbole autour de f0 (cf testChirp.py)
def single_chirp(inputValue, f0, Bandwidth, SymbolDuration, fe):
    chirpRate = Bandwidth / SymbolDuration # chirp rate, Hz/s
    offset = inputValue * Bandwidth / M # 156,25 Hz par unité de symbole
    t = np.arange(SAMPLES_PER_SYMBOL) / fe
    f = (f0 - Bandwidth/2) + offset + chirpRate*t # départ à f0 - BW/2 + décalage
    f = np.where(f >= f0 + Bandwidth/2, f - Bandwidth, f) # repli en haut de bande
    phase = 2*np.pi*np.cumsum(f)/fe # phase = intégrale de f
    return np.exp(1j*phase)

# une voie par porteuse : on met bout à bout les chirps des symboles de S[p]
x_porteuses = []
for p in range(NB_PORTEUSES):
    voie = []

    # préambule : faire k chirps de base sur la porteuse 0 seulement
    if p == 0:
        for i in range(NB_CHIRP_PREAMBLE):
            voie.append(single_chirp(0, fc[0], BW, Tsymb, fe))
    else:
        voie.append(np.zeros(NB_CHIRP_PREAMBLE * SAMPLES_PER_SYMBOL, dtype=complex))

    # data
    for k in S[p]:
        voie.append(single_chirp(k, fc[p], BW, Tsymb, fe))
    x_porteuses.append(np.concatenate(voie))


# ---------- 5. Somme ----------
nb_ech = len(x_porteuses[0]) # nombre d'échantillons d'une voie
x = np.zeros(nb_ech + NB_ECH_RETARD, dtype=complex) # signal vide de la bonne longueur

# Création échantillons : somme de ce qu'apporte chaque porteuse modulée
for n in range(nb_ech):           # pour chaque instant n
    for p in range(NB_PORTEUSES): # on ajoute l'échantillon n de chaque porteuse
        x[n] = x[n] + x_porteuses[p][n] # x[n] = x0[n] + x1[n] + x2[n] + x3[n]

# Ajout retard
for i in range(NB_ECH_RETARD):
    x = np.insert(x, 0, 0)

print("Signal émis :", len(x), "échantillons, durée", len(x)/fe, "s")
#print(x)

# ---------- 6. Plots ----------
t = np.arange(len(x)) / fe
n_aff = 3*SAMPLES_PER_SYMBOL # 3 premiers symboles

if 0:
    for p in range(NB_PORTEUSES):
        plt.plot(t[:n_aff]*1e3, x_porteuses[p][:n_aff].real)
        plt.title("Porteuse f%d = %d kHz, symboles %s" % (p, fc[p]/1e3, S[p][:3]))
        plt.xlabel("Time (ms)")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.show()

if 0:
    plt.plot(t[:n_aff]*1e3, x[:n_aff].real)
    plt.title("Somme des 4 porteuses")
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.show()

N = len(x)
X = np.fft.fftshift(np.fft.fft(x)) / N
fx = np.fft.fftshift(np.fft.fftfreq(N, d=1/fe))

if 0:
    plt.plot(fx/1e3, 20*np.log10(np.abs(X) + 1e-12))
    plt.xlim(-20, 120)
    plt.ylim(-100, -10)
    plt.title("Spectre de la somme")
    plt.xlabel("Frequency (kHz)")
    plt.ylabel("|X(f)| (dB)")
    plt.grid(True)
    plt.show()

if 0:
    plt.specgram(x[:6*Ns], NFFT=512, Fs=fe, noverlap=448) # 6 premiers symboles
    plt.ylim(0, 110e3)
    plt.title("Spectrogramme de la somme")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.show()

# https://numpy.org/doc/stable/reference/random/generated/numpy.random.standard_normal.html
# Bruit complexe gaussien (moyenne = 0) : x est complexe (I + jQ), donc on bruite les 2 voies
# /sqrt(2) : chaque voie a une variance 1/2, la puissance totale du bruit vaut 1
bruit = (np.random.standard_normal(N) + 1j*np.random.standard_normal(N)) / np.sqrt(2)
bruit *= 0  # Ajuster l'amplitude du bruit

signal_bruite = bruit + x

if 0:
    plt.plot(t[:n_aff]*1e3, bruit[:n_aff].real)
    plt.title("Bruit")
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.show()

# ---------- 5. Démodulateur ----------
# Multiplier par conjugué
"""
inputChirp : échantillons d'un seul chirp (Fe * TSymb échantillons)
f0 : Fréquence porteuse du chirp
"""
def demod_singlechirp(inputChirp, f0, Bandwidth, SymbolDuration, fe):
    conj = np.conjugate(single_chirp(0, f0, Bandwidth, SymbolDuration, fe)) #chirp de ref, descendant (conjugué)
    
    mult = conj * inputChirp
    
    N = np.size(mult)
    M = int(round(Bandwidth * SymbolDuration))                 # 2^SF

    spectrum = np.fft.fft(mult)

    # repli du spectre : les 2 raies dues au wrap (si fe > B)
    if N > M:
        folded = np.abs(spectrum[:M]) + np.abs(spectrum[N - M:])
    else:
        folded = np.abs(spectrum)
    
    k = int(np.argmax(folded))
    return k    #k: 0..127

# Test du demod chirp avec 1 valeur
#r = demod_singlechirp(single_chirp(120, fc[0], BW, Tsymb, fe), fc[0], BW, Tsymb, fe)
#print(r)    #affiche 120

def spectre_replie(seg, f0, B, Ts, fe):
    """FFT(seg * conj(chirp ref)), repliée sur M bins comme dans demod_singlechirp."""
    ref = np.conjugate(single_chirp(0, f0, B, Ts, fe))
    spectrum = np.fft.fft(seg * ref)
    N = len(seg)
    M = int(round(B * Ts))
    return np.abs(spectrum[:M]) + np.abs(spectrum[N - M:])

def retard_grossier(x, f0, B, Ts, fe):
    """Estimation à ±fe/(2B) échantillons, via la formule du prof"""
    M = int(round(B * Ts))
    cumul = np.zeros(M)
    # fenêtres j = 1 .. nb-1 : entièrement dans le préambule si 0 <= d < Ns
    for j in range(1, NB_CHIRP_PREAMBLE):
        cumul += spectre_replie(x[j*SAMPLES_PER_SYMBOL:(j+1)*SAMPLES_PER_SYMBOL], f0, B, Ts, fe)
    k = int(np.argmax(cumul))                  # pic, entre 0 et M-1
    return int(((-k) % M) * fe / B)            # d = (N/2 - imax) * fe/B

def synchroniser(x, f0, B, Ts, fe):
    d0 = retard_grossier(x, f0, B, Ts, fe)
    print("Retard grossier :", d0, "échantillons")
    debut_data = d0 + NB_CHIRP_PREAMBLE * SAMPLES_PER_SYMBOL
    # on rajoute un symbole de zéros : si d est surestimé de quelques échantillons,
    # le dernier symbole ne doit pas être perdu par le len(x)//N de demod_multi
    return np.concatenate([x[debut_data:], np.zeros(SAMPLES_PER_SYMBOL, dtype=complex)])

def demod_multi(x, fe, f0_list, B, Ts):
    nsym = len(x) // SAMPLES_PER_SYMBOL
    out = np.zeros((len(f0_list), nsym), dtype=int)
    for c, f0 in enumerate(f0_list):
        for s in range(nsym):
            seg = x[s*SAMPLES_PER_SYMBOL:(s+1)*SAMPLES_PER_SYMBOL]
            out[c, s] = demod_singlechirp(seg, f0, B, Ts, fe)
    return out

def demod_chain(x, fe, f0_list, B, Ts):
    # 1. démodulation : chaque canal lit le même x avec son f0
    out = demod_multi(x, fe, f0_list, B, Ts)      # forme (4, nsym)

    # 2. ré-entrelacement round-robin
    words = out.T.reshape(-1)                     # mot 4*s + c = out[c, s]

    # 3. mots -> bits (7 bits par mot, MSB en premier)
    bits = ((words[:, None] >> np.arange(6, -1, -1)) & 1).reshape(-1)
    return words, bits


def words_to_file(words, filename="out.bmp"):
    # mots -> bits (7 bits par mot, MSB en premier, même convention que l'émetteur)
    bits = ((words[:, None] >> np.arange(6, -1, -1)) & 1).astype(np.uint8).reshape(-1)

    # on garde un multiple de 8 bits (le padding éventuel de fin est jeté)
    bits = bits[: len(bits) // 8 * 8]

    # bits -> octets
    data = np.packbits(bits).tobytes()

    # le BMP indique sa taille réelle aux octets 2 à 5 (little endian) : on tronque dessus
    if data[:2] == b"BM":
        size = int.from_bytes(data[2:6], "little")
        data = data[:size]
        print("Fichier BMP OK")
    else:
        print("Attention : pas de signature 'BM' au début, décalage ou mauvais ordre de bits ?")

    with open(filename, "wb") as f:
        f.write(data)


signal_sync = synchroniser(signal_bruite, fc[0], BW, Tsymb, fe)
words, bits = demod_chain(signal_sync, fe, fc, BW, Tsymb)
print(words)
words_to_file(words, "out.bmp")
