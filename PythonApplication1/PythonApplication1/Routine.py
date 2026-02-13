import numpy as np
import time
import pyqtgraph as pg
import threading

import PySide6
from PySide6.QtWidgets import QApplication, QMainWindow, QTextEdit,QFileDialog
from PySide6.QtCore import QThread, Signal, QObject
from PySide6.QtWidgets import QMessageBox
from PySide6.QtWidgets import QDialog, QVBoxLayout
from PySide6.QtWidgets import QMessageBox

class RTPlotWidget_1(PySide6.QtWidgets.QWidget):

    def __init__(self,colors_id=None):

        super().__init__()
        

        self.setAttribute(PySide6.QtCore.Qt.WA_DeleteOnClose)

        self.label =  PySide6.QtWidgets.QLabel("Measurements...")
        self.label.setMinimumWidth(130)    
        self.label.setFont(PySide6.QtGui.QFont("Arial", 16))

        self.graphWidget=pg.PlotWidget()
        #self.setCentralWidget(self.graphWidget)
        self.graphWidget.setBackground('w')                
                       
        layout=PySide6.QtWidgets.QGridLayout()     
        layout.addWidget(self.label, 1, 0)     
        layout.addWidget(self.graphWidget, 2, 0)                   
        self.setLayout(layout)
                
        self.show()
                    
    def flatten(self,xss):
        return [x for xs in xss for x in xs]  
        
    def plot(self,x):
        #CRAZY, but qt does not like cycles, so we do by hands
        return
        
        if(len(x)>0):
            self.x1=x[0]
            self.line1.setData(self.x1)
        

    def hex_to_rgb(self,value):
        h = value.lstrip('#')
        return tuple(int(h[i:i+2], 16) for i in (0, 2 ,4))
        

    def updateText(self,text):
        self.label.setText("Measurement "+str(text))

class My_Thread(threading.Thread):    
    
    def __init__(self, target, args):                
        self.target = target
        self.args = args
        threading.Thread.__init__(self)
    def run(self):#-> None:
        self.target(*self.args)
        #self.finished.emit()
