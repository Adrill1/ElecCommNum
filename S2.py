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

# 7bits par symbole soit 128 chip et Tsymb = 2𝑆𝐹/BW= 128/20 000=64 ms et symb = BW/2𝑆𝐹 ≈ 156,25 symboles/s



# ---------- 4. Modulateurs CSS ----------
# chirp d'un symbole autour de f0 (cf testChirp.py)
def single_chirp(inputValue, f0, Bandwidth, SymbolPeriod, fe):
    nbEchantillons = int(round(fe * SymbolPeriod))
    chirpRate = Bandwidth / SymbolPeriod # chirp rate, Hz/s
    offset = inputValue * Bandwidth / M # 156,25 Hz par unité de symbole
    t = np.arange(nbEchantillons) / fe
    f = (f0 - Bandwidth/2) + offset + chirpRate*t # départ à f0 - BW/2 + décalage
    f = np.where(f >= f0 + Bandwidth/2, f - Bandwidth, f) # repli en haut de bande
    phase = 2*np.pi*np.cumsum(f)/fe # phase = intégrale de f
    return np.exp(1j*phase)

# une voie par porteuse : on met bout à bout les chirps des symboles de S[p]
x_porteuses = []
for p in range(NB_PORTEUSES):
    voie = []
    for k in S[p]:
        chirp = single_chirp(k, fc[p], BW, Tsymb, fe)
        voie.append(chirp)
    x_porteuses.append(np.concatenate(voie))


# ---------- 5. Somme ----------
nb_ech = len(x_porteuses[0]) # nombre d'échantillons d'une voie
x = np.zeros(nb_ech, dtype=complex) # signal vide de la bonne longueur
for n in range(nb_ech): # pour chaque instant n
    for p in range(NB_PORTEUSES): # on ajoute l'échantillon n de chaque porteuse
        x[n] = x[n] + x_porteuses[p][n] # x[n] = x0[n] + x1[n] + x2[n] + x3[n]
print("Signal émis :", len(x), "échantillons, durée", len(x)/fe, "s")



# ---------- 6. Plots ----------
t = np.arange(len(x)) / fe
n_aff = 3*Ns # 3 premiers symboles

for p in range(NB_PORTEUSES):
    plt.plot(t[:n_aff]*1e3, x_porteuses[p][:n_aff].real)
    plt.title("Porteuse f%d = %d kHz, symboles %s" % (p, fc[p]/1e3, S[p][:3]))
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.show()

plt.plot(t[:n_aff]*1e3, x[:n_aff].real)
plt.title("Somme des 4 porteuses")
plt.xlabel("Time (ms)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()

N = len(x)
X = np.fft.fftshift(np.fft.fft(x)) / N
fx = np.fft.fftshift(np.fft.fftfreq(N, d=1/fe))

plt.plot(fx/1e3, 20*np.log10(np.abs(X) + 1e-12))
plt.xlim(-20, 120)
plt.ylim(-100, -10)
plt.title("Spectre de la somme")
plt.xlabel("Frequency (kHz)")
plt.ylabel("|X(f)| (dB)")
plt.grid(True)
plt.show()

plt.specgram(x[:6*Ns], NFFT=512, Fs=fe, noverlap=448) # 6 premiers symboles
plt.ylim(0, 110e3)
plt.title("Spectrogramme de la somme")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.show()

# https://numpy.org/doc/stable/reference/random/generated/numpy.random.standard_normal.html
# Bruit distribution normale (moyenne = 0, sigma = 1)
bruit = np.random.standard_normal(N)
bruit *= 1  # Ajuster l'amplitude du bruit



