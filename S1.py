from PIL import Image
import numpy as np
import sys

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
    #print(paquet) #Pour afficher simplement les paquets de 7 bits
    #print(k)
print(len(symboles)/NB_PORTEUSES)

# rangement en 4 lignes : la ligne p = symboles envoyés sur la porteuse p
S = []
for p in range(NB_PORTEUSES):
    S.append(symboles[p::NB_PORTEUSES])

nb_symb = len(S[0])


print("Symboles par porteuse :", nb_symb)

#file2=open("Imagerecu.bmp","wb")
#file2.write(data)

# 7bits par symbole soit 128 chip et Tsymb = 2𝑆𝐹/BW= 128/20 000=64 ms et symb = BW/2𝑆𝐹 ≈ 156,25 symboles/s 








