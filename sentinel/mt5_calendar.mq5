// Optional read-only calendar exporter. Run once as a script on an existing terminal.
#property script_show_inputs
input int ServerUtcOffsetMinutes = 9999; // set broker offset explicitly
input int Days = 7; // use a window with one constant server UTC offset
string field(string text) {
   StringReplace(text,","," ");
   StringReplace(text,"\n"," ");
   StringReplace(text,"\r"," ");
   return text;
}
string stamp(datetime t) {
   string str=TimeToString(t,TIME_DATE|TIME_SECONDS);
   StringReplace(str,".","-");
   StringReplace(str," ","T");
   return str+"Z";
}
string value(long v) {
   return v==LONG_MIN ? "" : DoubleToString((double)v/1000000.0,6);
}
void OnStart() {
   if(MathAbs(ServerUtcOffsetMinutes)>840 || Days<1 || Days>30) {
      Print("Set server offset in minutes and choose a constant-offset window.");
      return;
   }
   MqlCalendarValue rows[];
   datetime now=TimeTradeServer();
   if(now==0 || CalendarValueHistory(rows,now,now+Days*86400)<0) {
      Print("Calendar unavailable ",GetLastError());
      return;
   }
   int file=FileOpen("sentinel.csv",FILE_WRITE|FILE_CSV|FILE_ANSI,',',CP_UTF8);
   if(file==INVALID_HANDLE)return;
   FileWrite(file,"id","kind","name","country","currency","importance","units","scheduled","previous","forecast");
   for(int i=0;i<ArraySize(rows);i++) {
      MqlCalendarEvent event;
      MqlCalendarCountry country;
      if(!CalendarEventById(rows[i].event_id,event) || !CalendarCountryById(event.country_id,country))continue;
      if(event.time_mode!=CALENDAR_TIMEMODE_DATETIME || rows[i].time<=now)continue;
      string level=event.importance==CALENDAR_IMPORTANCE_HIGH ? "high" :
                   event.importance==CALENDAR_IMPORTANCE_MODERATE ? "medium" : "low";
      FileWrite(file,(string)rows[i].id,"MT5_"+(string)event.id,field(event.name),country.code,country.currency,level,
           EnumToString(event.unit)+" "+EnumToString(event.multiplier),stamp(rows[i].time-ServerUtcOffsetMinutes*60),
           value(rows[i].prev_value),value(rows[i].forecast_value));
   }
   FileClose(file);
}
