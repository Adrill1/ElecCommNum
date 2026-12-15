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
NB_ECH_RETARD = 20

fe = 1e6
BW =20e3
SF= 7
M=2**SF
Tsymb=M/BW
Ns = int(round(fe * Tsymb))
fc = [15e3, 40e3, 65e3, 90e3] # fc[0], fc[1], fc[2], fc[3]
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
def single_chirp(k, f0, BW, Tsymb, fe):
    Ns = int(round(fe * Tsymb))
    chirp_rate = BW / Tsymb # chirp rate, Hz/s
    offset = k * BW / M # 156,25 Hz par unité de symbole
    t_local = np.arange(Ns) / fe
    f = (f0 - BW/2) + offset + chirp_rate*t_local # départ à f0 - BW/2 + décalage
    f = np.where(f >= f0 + BW/2, f - BW, f) # repli en haut de bande
    phase = 2*np.pi*np.cumsum(f)/fe # phase = intégrale de f
    return np.exp(1j*phase)

# pour chaque porteuse : on met bout à bout les chirps des symboles de S[p]
x_porteuses = []
for p in range(NB_PORTEUSES):
    x_p = []

    #ajout preambule
    for i in range(NB_CHIRP_OFFSET):
        chirp = single_chirp(0, fc[p], BW, Tsymb, fe)
        x_p.append(chirp)

    for k in S[p]:
        chirp = single_chirp(k, fc[p], BW, Tsymb, fe)
        x_p.append(chirp)
    x_porteuses.append(np.concatenate(x_p))


# ---------- 5. Somme ----------
N = len(x_porteuses[0]) # nombre d'échantillons d'une porteuse
x = np.zeros(N, dtype=complex) # signal vide de la bonne longueur
for n in range(N): # pour chaque instant n
    for p in range(NB_PORTEUSES): # on ajoute l'échantillon n de chaque porteuse
        x[n] = x[n] + x_porteuses[p][n] # x[n] = x0[n] + x1[n] + x2[n] + x3[n]
print("Signal émis :", len(x), "échantillons, durée", len(x)/fe, "s")

# Ajout retard
for i in range(NB_ECH_RETARD):
    x = np.insert(x, 0, 0)

# ---------- 6. Plots ----------
t = np.arange(len(x)) / fe
n_aff = 3*Ns # 3 premiers symboles

for p in range(NB_PORTEUSES):
    plt.plot(t[:n_aff]*1e3, x_porteuses[p][:n_aff].real)
    plt.title("Porteuse fc[%d] = %d kHz, symboles %s" % (p, fc[p]/1e3, S[p][:3]))
    plt.xlabel("Temps (ms)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.show()

plt.plot(t[:n_aff]*1e3, x[:n_aff].real)
plt.title("Somme des 4 porteuses")
plt.xlabel("Temps (ms)")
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
plt.xlabel("Fréquence (kHz)")
plt.ylabel("|X(f)| (dB)")
plt.grid(True)
plt.show()

plt.specgram(x[:6*Ns], NFFT=512, Fs=fe, noverlap=448) # 6 premiers symboles
plt.ylim(0, 110e3)
plt.title("Spectrogramme de la somme")
plt.xlabel("Temps (s)")
plt.ylabel("Fréquence (Hz)")
plt.show()

# https://numpy.org/doc/stable/reference/random/generated/numpy.random.standard_normal.html
# Bruit complexe gaussien (moyenne = 0) : x est complexe (I + jQ), donc on bruite les 2 voies
# /sqrt(2) : chaque voie a une variance 1/2, la puissance totale du bruit vaut 1
bruit = (np.random.standard_normal(N) + 1j*np.random.standard_normal(N)) / np.sqrt(2)
bruit *= 1  # Ajuster l'amplitude du bruit


X_bruit = np.fft.fftshift(np.fft.fft(bruit))
fx = np.fft.fftshift(np.fft.fftfreq(N, d=1/fe))

plt.plot(fx, np.abs(X_bruit) / N)
plt.title("FFT du bruit")
plt.xlabel("Fréquence (Hz)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()



x_bruite = bruit + x

X_bruite = np.fft.fftshift(np.fft.fft(x_bruite)) / N
fx = np.fft.fftshift(np.fft.fftfreq(N, d=1/fe))

plt.plot(fx/1e3, 20*np.log10(np.abs(X_bruite) + 1e-12))
plt.xlim(-20, 120)
plt.ylim(-100, -10)
plt.title("Spectre du signal bruité (bruit + x)")
plt.xlabel("Fréquence (kHz)")
plt.ylabel("|X(f)| (dB)")
plt.grid(True)
plt.show()

# ---------- 7. Démodulateurs CSS ----------
# multiplication par le chirp conjugué (k = 0) puis FFT sur Ns points
# 1 case de FFT = fe/Ns = BW/M = 156,25 Hz = 1 symbole=[7bits]
def demod_css(r, f0, BW, Tsymb, fe, M, nb_symb):
    Ns = int(round(fe * Tsymb))# AN : fe * Tsymbol =  1 000 000 * 0,0064 s = 6400 qui est le nombre d'échantillons dans un symbole
    ref = np.conj(single_chirp(0, f0, BW, Tsymb, fe))  # chirp de référence conjugué pour le passage à l'inverse inverse 
    symboles_rec = []                                  # initialisation d'un tableau vide pour reconstruire l'image 
    for n in range(nb_symb):                           # Boucle n allant de 0 nb_symb = len(S[0]) = 112 
        fenetre = np.zeros(Ns, dtype=complex)
        for m in range(Ns):
            fenetre[m] = r[n*Ns + m]                     # échantillons du symbole n
        
        spectre = np.abs(np.fft.fft(fenetre * ref))    # déchirp + FFT
        zone_A = spectre[0:M]                          # morceau avant le repli (fréquences positives)
        zone_B = spectre[Ns-M:Ns]                      # morceau après le repli (fréquences négatives)
        spectre_utile = zone_A + zone_B                # on recolle les 2 morceaux du symbole
        k = int(np.argmax(spectre_utile))
        symboles_rec.append(k)
    return symboles_rec

# une démodulation par porteuse : R[p] = symboles reçus sur la porteuse p
R = []                          #Initialisation d'un tableau vide 
for p in range(NB_PORTEUSES):   #Boucle allant de 0 à 3 soit 4 porteuse 
    R.append(demod_css(x_bruite, fc[p], BW, Tsymb, fe, M, nb_symb))#On remplit R avec la demodulation du signal X qui est bruité en avec comme parametre fc[p]


#Boucle de verification du tableau de sortie en comparaison avec celui d'entrer 
for p in range(NB_PORTEUSES):    
    erreurs = 0
    for n in range(nb_symb):
        if R[p][n] != S[p][n]:
            erreurs += 1
    print("Porteuse", p, ":", erreurs, "symboles faux sur", nb_symb)


# ---------- 8. Logique P/S ----------
# inverse de S[p] = symboles[p::NB_PORTEUSES] : on relit les porteuses à tour de rôle
symboles_rec = []
for n in range(nb_symb):
    for p in range(NB_PORTEUSES):
        symboles_rec.append(R[p][n])

# chaque symbole redonne 7 bits
trame_rec = ""
for k in symboles_rec:
    trame_rec += format(k, "07b")

# on enlève les zéros de bourrage ajoutés à l'émission
trame_rec = trame_rec[:8*len(data)]

erreurs_bits = 0
for i in range(len(trame_rec)):
    if trame_rec[i] != trame[i]:
        erreurs_bits += 1
print("TEB :", erreurs_bits, "/", len(trame_rec), "=", erreurs_bits/len(trame_rec))


# ---------- 9. Fichier image ----------
# paquets de 8 bits -> octets
octets = []
for i in range(0, len(trame_rec), 8):
    octets.append(int(trame_rec[i:i+8], 2))
octets = bytes(octets)

file2 = open("imageRecue.bmp", "wb")
file2.write(octets)
file2.close()
print("Fichier identique :", octets == data)


