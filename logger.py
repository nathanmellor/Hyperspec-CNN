import sys
import time
import os

class Logger():
    def __init__(self, path, append, fields):
        
        self.fields = fields
        self.path = path
        self.append = append
        self.file = open(path,'a' if append else 'w' ) 

        if not append:
            self.file.write(','.join(self.fields) + '\n')

        self.file.close()
        
    def log(self, data):
        
        self.file = open(self.path,'a')
        
        # Reject with missing fields
        for f in self.fields:
            if not f in data:
                raise Exception("Field not found in supplied data")

        self.file.write(','.join([str(data[f]) for f in self.fields]) + '\n')

        self.file.close()

