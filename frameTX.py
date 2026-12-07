# -*- coding: utf-8 -*-
"""
Created on Wed Dec 09 16:10:00 2024

@author: Arnaud
"""
import numpy as np
import adi

sample_rate = 1e6
center_freq = 868.1e6 # Hz
sps = 64

code = [1,1,1,1,1,0,0,1,1,0,1,0,1,0,0,0]
preamble = [0xAA,0xAA,0xAA,0xAA,0xAA,0xAA,0xAA,0xAA,0x9F,0x15] #code = 1,1,1,1, 1,0,0,1, 1,0,1,0, 1,0,0,0
lgIdle = 10
lgIdleTail = 10
ByteIdle = 0xFF

file = open('imageS.bmp','rb')
data=file.read()
dataImg=list(data)
lgData = len(dataImg)
file.close()

###########################################################################################################
############################# Pluto communication functions ###############################################
###########################################################################################################

def PlutoInit(N):
    sdr = adi.Pluto("ip:192.168.2.1")
    sdr.sample_rate = int(sample_rate)    
    #config Rx
    sdr.rx_rf_bandwidth = int(sample_rate) # filter cutoff, just set it to the same as sample rate
    sdr.rx_lo = int(center_freq)
    sdr.gain_control_mode_chan0 = 'manual'
    sdr.rx_hardwaregain_chan0 = 40 # dB, increase to increase the receive gain, but be careful not to saturate the ADC
    sdr.rx_buffer_size = N # this is the buffer the Pluto uses to buffer samples
    # Config Tx
    sdr.tx_rf_bandwidth = int(sample_rate) # filter cutoff, just set it to the same as sample rate
    sdr.tx_lo = int(center_freq)
    sdr.tx_hardwaregain_chan0 = -50 # Increase to increase tx power, valid range is -90 to 0 dB
    return sdr

def PlutoTxCont(samples):
    # Start the transmitter
    sdr.tx_cyclic_buffer = True # Enable cyclic buffers to transmit continuously
    sdr.tx(samples) # start transmitting
    
def PlutoStopTx():
    # Stop transmitting
    sdr.tx_destroy_buffer()    
    
def PlutoStopRx():
    # Stop receiving, flush the rx buffer
    sdr.rx_destroy_buffer()
    
def PlutoRx():    
    return sdr.rx()

#########################################################################
#########################################################################
# Main
#########################################################################
#########################################################################

####### Build Tx Frame according
data=dataImg
lgData = len(data)
lgDataMSB=[np.ubyte((lgData&0xFF00)>>8)]
lgDataLSB=[np.ubyte((lgData&0x00FF))]
userData = lgDataMSB + lgDataLSB + data
idleHead = np.zeros(lgIdle,dtype=int)
idleTail = np.zeros(lgIdleTail,dtype=int)
for i in range(lgIdle):
    idleHead[i]=ByteIdle
Frame = idleHead.tolist() + preamble + userData + idleTail.tolist()

####### Init Pluto SDR
num_symbols = len(Frame)
N = num_symbols*sps*3
sdr = PlutoInit(N)