from PIL import Image
import numpy as np
import sys
import matplotlib.pyplot as plt

file=open("imageS.bmp", "rb")
data=file.read()
print(len(data),"octets")

trame = "".join(format(octet, "08b") for octet in data)
print(len(trame),"bits")
print(trame[:len(trame)])

NB_CHIRP_OFFSET = 4
NB_CHIRP_DESC = NB_CHIRP_OFFSET
NB_ECH_RETARD = 20


fe = 1e6
BW =20e3
SF= 7
M=2**SF
Tsymb=M/BW
Ns = int(round(fe * Tsymb))
fc = [15e3, 40e3, 65e3, 90e3] # f0, f1, f2, f3
NB_PORTEUSES = len(fc)
# ---------- 3. Logique S/P ----------
bloc = SF * NB_PORTEUSES #28bits

# Si jamais la division de len(trame)n'est pas paire alors ça veut dire que le dernier bloc de 28 bit ne sera pas complet ce
#qui implique que
reste=len(trame)%bloc
if reste!=0:
    trame+= "0"*(bloc-reste)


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

nb_symb = len(S[0])


print("Symboles par porteuse :", nb_symb)

#file2=open("Imagerecu.bmp","wb")
#file2.write(data)

# 7bits par symbole soit 128 chip et Tsymb = 2𝑆𝐹/BW= 128/20 000=6,4 ms et symb = BW/2𝑆𝐹 ≈ 156,25 symboles/s



# ---------- 4. Modulateurs CSS ----------
# chirp d'un symbole autour de f0 (cf testChirp.py)
def single_chirp(inputValue, f0, Bandwidth, SymbolDuration, fe):
    nbEchantillons = int(round(fe * SymbolDuration))
    chirpRate = Bandwidth / SymbolDuration # chirp rate, Hz/s
    offset = inputValue * Bandwidth / M # 156,25 Hz par unité de symbole
    t = np.arange(nbEchantillons) / fe
    f = (f0 - Bandwidth/2) + offset + chirpRate*t # départ à f0 - BW/2 + décalage
    f = np.where(f >= f0 + Bandwidth/2, f - Bandwidth, f) # repli en haut de bande
    phase = 2*np.pi*np.cumsum(f)/fe # phase = intégrale de f
    return np.exp(1j*phase)

# chirp descendant autour de f0 : de f0 + BW/2 à f0 - BW/2 (pour le SFD)
def single_downchirp(f0, Bandwidth, SymbolDuration, fe):
    nbEchantillons = int(round(fe * SymbolDuration))
    chirpRate = Bandwidth / SymbolDuration
    t = np.arange(nbEchantillons) / fe
    f = (f0 + Bandwidth/2) - chirpRate*t
    phase = 2*np.pi*np.cumsum(f)/fe
    return np.exp(1j*phase)

# une voie par porteuse : on met bout à bout les chirps des symboles de S[p]
x_porteuses = []
for p in range(NB_PORTEUSES):
    voie = []

    #ajout preambule : chirps montants
    for i in range(NB_CHIRP_OFFSET):
        chirp = single_chirp(0, fc[p], BW, Tsymb, fe)
        voie.append(chirp)

    #ajout SFD : chirps descendants
    for i in range(NB_CHIRP_DESC):
        chirp = single_downchirp(fc[p], BW, Tsymb, fe)
        voie.append(chirp)

    #ajout data
    for k in S[p]:
        chirp = single_chirp(k, fc[p], BW, Tsymb, fe)
        voie.append(chirp)
    x_porteuses.append(np.concatenate(voie))


# ---------- 5. Somme ----------
x = np.sum(x_porteuses, axis=0) # x[n] = x0[n] + x1[n] + x2[n] + x3[n]

# Ajout retard : NB_ECH_RETARD zéros au début
x = np.concatenate([np.zeros(NB_ECH_RETARD, dtype=complex), x])

print("Signal émis :", len(x), "échantillons, durée", len(x)/fe, "s")
print(x)

# ---------- 6. Plots ----------
t = np.arange(len(x)) / fe
n_aff = 3*Ns # 3 premiers symboles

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
bruit *= 10  # Ajuster l'amplitude du bruit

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
def demod_singlechirp(inputChirp, f0, Bandwidth, SymbolDuration, fe):
    conj = np.conjugate(single_chirp(0, f0, Bandwidth, SymbolDuration, fe)) #chirp de ref
    mult = conj * inputChirp
    
    N = np.size(mult)
    M = int(round(Bandwidth * SymbolDuration))                 # 2^SF

    spectrum = np.fft.fft(mult)

    # repli du spectre : les 2 raies dues au wrap (utile si fe > B)
    if N > M:
        folded = np.abs(spectrum[:M]) + np.abs(spectrum[N - M:])
    else:
        folded = np.abs(spectrum)
    
    k = int(np.argmax(folded))
    return k    #k: 0..127

# Test du demod chirp avec 1 valeur
#r = demod_singlechirp(single_chirp(120, fc[0], BW, Tsymb, fe), fc[0], BW, Tsymb, fe)
#print(r)    #affiche 120

def demod_multi(x, fe, f0_list, B, Ts):
    N = int(round(fe * Ts))          # échantillons par symbole
    nsym = int(round(len(x) / N))     # arrondi : tolère une erreur de synchro de quelques échantillons
    if len(x) < nsym * N:             # complète le dernier symbole tronqué par des zéros
        x = np.concatenate([x, np.zeros(nsym * N - len(x), dtype=complex)])
    out = np.zeros((len(f0_list), nsym), dtype=int)
    for c, f0 in enumerate(f0_list):
        for s in range(nsym):
            seg = x[s*N:(s+1)*N]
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
    else:
        print("Attention : pas de signature 'BM' au début, décalage ou mauvais ordre de bits ?")

    with open(filename, "wb") as f:
        f.write(data)

# ---------- 7. Synchronisation sur le préambule ----------
# Spectre d'une fenêtre d'un symbole après dechirp (multiplication par le conjugué de l'upchirp 0)
# fftshift : 0 Hz se retrouve à l'indice N/2
# on additionne les 4 porteuses pour être plus robuste au bruit
def spectre_dechirp(seg, f0_list, Bandwidth, SymbolDuration, fe):
    N = np.size(seg)
    spectre = np.zeros(N)
    for f0 in f0_list:
        conj = np.conjugate(single_chirp(0, f0, Bandwidth, SymbolDuration, fe)) #chirp de ref
        mult = conj * seg
        spectre = spectre + np.abs(np.fft.fftshift(np.fft.fft(mult)))
    return spectre

# Estimation du retard avec la formule du prof : Neff = fe/B * (N/2 - imax)
# un retard de tau échantillons donne, après dechirp, un pic à -tau*B/fe cases de 0 Hz
# résolution : 1 case = fe/B = 50 échantillons
def estimer_retard(x, f0_list, Bandwidth, SymbolDuration, fe):
    N = int(round(fe * SymbolDuration))      # échantillons par symbole
    M = int(round(Bandwidth * SymbolDuration))   # 2^SF
    seg = x[N:2*N]                           # 2e chirp du préambule (on suppose retard < Ns)
    spectre = spectre_dechirp(seg, f0_list, Bandwidth, SymbolDuration, fe)

    # on cherche le pic entre N/2 - M et N/2 + M (bande du chirp)
    debut = N//2 - M
    fin = N//2 + M
    imax = debut + int(np.argmax(spectre[debut:fin+1]))

    Neff = int(round(fe/Bandwidth * (N/2 - imax)))   # formule du prof
    Neff = Neff % N                                  # le préambule se répète tous les Ns
    return Neff

# Affinage du retard : la formule n'est précise qu'à ±25 échantillons
# on teste tous les décalages autour de Neff et on garde celui qui corrèle le mieux avec l'upchirp
def affiner_retard(x, Neff, f0_list, Bandwidth, SymbolDuration, fe):
    N = int(round(fe * SymbolDuration))
    pas = int(round(fe / Bandwidth))         # 1 case de FFT = 50 échantillons
    meilleur_n = Neff
    meilleur_score = 0
    for n in range(Neff - pas, Neff + pas + 1):
        seg = x[N+n : 2*N+n]                 # fenêtre calée sur le 2e chirp si n = retard
        score = 0
        for f0 in f0_list:
            conj = np.conjugate(single_chirp(0, f0, Bandwidth, SymbolDuration, fe))
            score = score + abs(np.sum(seg * conj))
        if score > meilleur_score:
            meilleur_score = score
            meilleur_n = n
    return meilleur_n % N

# Recherche du SFD : on part de n0 (début d'un upchirp) et on avance d'un symbole à la fois
# jusqu'au premier symbole qui ressemble plus à un downchirp qu'à un upchirp
def trouver_sfd(x, n0, f0_list, Bandwidth, SymbolDuration, fe):
    N = int(round(fe * SymbolDuration))
    i = n0
    while i + N <= len(x):
        seg = x[i:i+N]
        score_up = 0
        score_down = 0
        for f0 in f0_list:
            up = np.conjugate(single_chirp(0, f0, Bandwidth, SymbolDuration, fe))
            down = np.conjugate(single_downchirp(f0, Bandwidth, SymbolDuration, fe))
            score_up = score_up + abs(np.sum(seg * up))
            score_down = score_down + abs(np.sum(seg * down))
        if score_down > score_up:
            return i
        i = i + N
    print("Attention : SFD non trouvé")
    return n0


Neff = estimer_retard(signal_bruite, fc, BW, Tsymb, fe)
n0 = affiner_retard(signal_bruite, Neff, fc, BW, Tsymb, fe)
print("Retard avec la formule :", Neff, "| après affinage :", n0, "| réel :", NB_ECH_RETARD)

# Retard en temporel : signal reçu, signal compensé et signal émis (sans bruit pour que ce soit lisible)
if 1:
    n_aff = NB_ECH_RETARD + 100
    n = np.arange(n_aff)
    plt.plot(n, x[:n_aff].real, label="Reçu (retard de %d éch.)" % NB_ECH_RETARD)
    plt.plot(n, x[n0:n0+n_aff].real, "--", label="Reçu compensé (décalé de n0 = %d éch.)" % n0)
    plt.plot(n, x[NB_ECH_RETARD:NB_ECH_RETARD+n_aff].real, ":", color="k", label="Émis")
    plt.axvline(n0, color="r", label="n0")
    plt.title("Retard et compensation du retard")
    plt.xlabel("Échantillon")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)
    plt.show()

# Retard en fréquentiel : spectre après dechirp, avant puis après compensation du retard
if 1:
    cases = np.arange(-M, M+1)                       # cases autour de 0 Hz (indice N/2)
    spectre_avant = spectre_dechirp(signal_bruite[Ns:2*Ns], fc, BW, Tsymb, fe)
    spectre_apres = spectre_dechirp(signal_bruite[Ns+n0:2*Ns+n0], fc, BW, Tsymb, fe)
    imax = Ns//2 - int(round(Neff * BW / fe))       # position du pic donnée par la formule

    plt.subplot(2, 1, 1)
    plt.plot(cases, spectre_avant[Ns//2-M : Ns//2+M+1])
    plt.axvline(imax - Ns//2, color="r", linestyle="--", label="imax - N/2 = %d" % (imax - Ns//2))
    plt.title("Avant : Neff = fe/B*(N/2 - imax) = %d éch." % Neff)
    plt.ylabel("|FFT|")
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(cases, spectre_apres[Ns//2-M : Ns//2+M+1], color="g")
    plt.title("Après compensation de n0 = %d éch. : pic ramené à 0" % n0)
    plt.xlabel("Case de FFT par rapport à N/2 (1 case = %.2f Hz)" % (BW/M))
    plt.ylabel("|FFT|")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

n_sfd = trouver_sfd(signal_bruite, n0, fc, BW, Tsymb, fe)
debut_data = n_sfd + NB_CHIRP_DESC * Ns
print("SFD à", n_sfd, "-> début des données à", debut_data)
words, bits = demod_chain(signal_bruite[debut_data:], fe, fc, BW, Tsymb)
print(words)
words_to_file(words, "out.bmp")
