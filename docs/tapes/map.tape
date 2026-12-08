# Colour maps: global elevation (auto diverging scale), then a zoomed, dated temperature map.
Output docs/media/map.gif
Set Height 820
Source docs/tapes/_settings.tape

Type "ncgaze demo.nc elevation -P"
Sleep 400ms
Enter
Sleep 4s
Type "clear"
Enter
Type "ncgaze demo.nc tas --sel time=2023-01-15 --sel lat=20..75,lon=-170..-50 -P"
Sleep 400ms
Enter
Sleep 5s
