# Time series by station name, and a histogram.
Output docs/media/series.gif
Set Height 700
Source docs/tapes/_settings.tape

Type 'ncgaze demo.nc discharge --sel station="Cedar Creek" -P --height 18'
Sleep 400ms
Enter
Sleep 4s
Type "clear"
Enter
Type "ncgaze demo.nc tas --sel time=2023-07-01..2023-07-31 --plot hist -P"
Sleep 400ms
Enter
Sleep 5s
