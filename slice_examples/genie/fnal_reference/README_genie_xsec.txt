GENIE XML Cross Section Spline files for
   version v3_06_02 qualifier GHE1900a00000:k55:e5000
   using the "GHE19_00a_00_000" tune, and "Default" TuneGeneratorList
   neutrino energies 0.01 GeV to 5000.0 GeV, with 6 nu flavors
   55 knots, spaced logarithmically

Files:

  README                - this file

  gxspl-freenuc.xml.gz         - splines for all nu flavors on {proton,neutron}
  gxspl-NUbig.xml.gz    -   + very large set of isotopes
  gxspl-NUsmall.xml    -   + reduced set of isotopes

  xsec_graphs.root  - TGraph evaluations of some splines

  reduce_gxspl.awk      - script for creating XML spline files with
                          particular nu flavors and target isotopes removed

Creating new spline files from the "big" file:

 * edit the reduce_gxspl.awk file to change the list of flavor/isotopes
 * run the command:

     nohup zcat gxspl-NUbig.xml 2>/dev/null | \
      gawk -f reduce_gxspl.awk > gxspl-ALTsmall.xml 2>/dev/null &


gxspl-NUbig.xml contains cross sections on the following neutrino flavors:
    12  nue       
   -12  nuebar    
    14  numu      
   -14  numubar   
    16  nutau     
   -16  nutaubar  

and 47 isotopes:

   free-n
   H1     H2   
   Be9  
   B10    B11  
   C12    C13  
   N14    N15  
   O16    O17    O18  
   F19  
   Na23 
   Al27 
   Si28   Si29   Si30 
   Cl35   Cl36   Cl37 
   Ar36   Ar38   Ar39   Ar40 
   Fe54   Fe56   Fe57   Fe58 
   Ni58   Ni59   Ni60   Ni61   Ni62   Ni64 
   Cu63   Cu64   Cu65 
   Br79   Br80   Br81 
   W180   W182   W183   W184   W186 


gxspl-NUsmall.xml contains:
neutrino flavors: 12 -12 14 -14 16 -16
and a more limited list of 29 isotopes: 

   free-n
   H1     H2   
   Be9  
   B11  
   C12  
   N14  
   O16  
   F19  
   Na23 
   Al27 
   Si28 
   Cl35   Cl36   Cl37 
   Ar40 
   Fe54   Fe56   Fe57   Fe58 
   Ni58   Ni59   Ni60 
   Cu63   Cu64   Cu65 
   Br80 
   W183   W184 

