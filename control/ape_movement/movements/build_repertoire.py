import json,collections
P='https://pmc.ncbi.nlm.nih.gov/articles/'; D='https://doi.org/'
F='full text'; A='abstract only'; T='table read through a page reader, row sums checked'; S='fact sheet, secondary'
SRC={
'hunt16':('Hunt 2016, J Anat, Table 3 (compiles field studies)',P+'PMC4804131/',T),
'king':('King et al. 2026, J Anat',P+'PMC12779408/',F),
'salmi':('Salmi et al. 2026, Am J Primatol',P+'PMC13725649/',F),
'thompson':('Thompson et al. 2018, AJPA',D+'10.1002/ajpa.23404',A),
'neuf17':('Neufuss et al. 2017, AJPA (manuscript)','https://kar.kent.ac.uk/id/document/197728',F),
'remis':('Remis 1995, AJPA',D+'10.1002/ajpa.1330970408',A),
'doran97':('Doran 1997, J Hum Evol',D+'10.1006/jhev.1996.0095',A),
'cult':('Robbins et al. 2016, PLoS ONE, Table 3',P+'PMC5014408/',F),
'chest':('Wright et al. 2021, Sci Rep',P+'PMC8032651/',F),
'salmi20':('Salmi & Munoz 2020, Primates',D+'10.1007/s10329-019-00782-5',A),
'gplay':('Cordoni et al. 2022, Primates, Table 2 (play catalogue)',P+'PMC9061689/',F),
'byrne':('Byrne et al. 2017, Anim Cogn, gesture table',P+'PMC5486474/',F),
'spin':('Lameira & Perlman 2023, Primates',P+'PMC10185630/',F),
'water':('Costa et al. 2019, Primates',D+'10.1007/s10329-019-00749-6',A),
'air':('Hedwig-type review of gorilla display citing Schaller 1963, J Lang Evol 2017','https://academic.oup.com/jole/article/2/2/126/3869489','full text through a page reader'),
'sdgor':('San Diego Zoo library, western gorilla','https://ielc.libguides.com/sdzg/factsheets/westernlowlandgorilla/behavior',S),
'bonzoo':('Perrot et al. 2026, Am J Primatol',P+'PMC13685059/',F),
'ramos':('Ramos 2014 (thesis), quoted in Perrot et al. 2026, Table 4',P+'PMC13685059/','quoted in another paper, original not opened'),
'boncl':('Druelle et al. 2024, AJPA',D+'10.1002/ajpa.24894',A),
'scoop':('Pashchevskaya et al. 2024, Primates',P+'PMC11018684/',F),
'nish':('Nishida et al. 1999, Anthropol Sci, catalogue of Mahale chimpanzees with bonobo comparison','https://www.jstage.jst.go.jp/article/ase1993/107/2/107_2_141/_pdf',F),
'bonplay':('Palagi & Paoli 2007, AJPA',D+'10.1002/ajpa.20657',A),
'bontick':('Demuru et al. 2026, Am J Primatol',P+'PMC13691923/',F),
'sdbon':('San Diego Zoo library, bonobo','https://ielc.libguides.com/sdzg/factsheets/bonobo/behavior',S),
'issa22':('Drummond-Clarke et al. 2022, Sci Adv',P+'PMC9750136/',F),
'issa24':('Drummond-Clarke et al. 2024, quoted in Perrot et al. 2026, Table 4',P+'PMC13685059/','number quoted in another paper; abstract of the original read'),
'stan':('Stanford 2006, AJPA','https://dornsife.usc.edu/stanford/wp-content/uploads/sites/219/2023/10/2006Arboreal-bipedalism-in-wild-chimpanzees-implications.pdf',F),
'risk':('Murray et al. 2026, iScience',P+'PMC12834104/',F),
'hunt92':('Hunt 1992, AJPA',D+'10.1002/ajpa.1330870108',A),
'mack':('MacKenzie et al. 2025, Am J Primatol',D+'10.1002/ajp.70036',A),
'sarr':('Sarringhaus et al. 2022, quoted in Orlikoff et al. 2026',P+'PMC13051453/','quoted in another paper'),
'orl':('Orlikoff et al. 2026, AJBA',P+'PMC13051453/',F),
'orzoo':('Geijtenbeek et al. 2026, Anim Welfare','https://europepmc.org/search?query=Enclosures%20with%20flexible%20structures%20orangutans',A),
'orplay':('Kunz et al. 2024, Int J Primatol',P+'PMC11339113/',F),
'orcul':('Orangutan Network, University of Zurich, list of behaviours','https://www.iea.uzh.ch/en/research/orangutannetwork/culturelist.html','page read'),
'sdor':('San Diego Zoo library, orangutans','https://ielc.libguides.com/sdzg/factsheets/orangutans/behavior',S),
'holes':('Sharma et al. 2016, Behav Processes',D+'10.1016/j.beproc.2016.05.006',A),
'cao':('Fan et al. 2013, Integr Zool',D+'10.1111/j.1749-4877.2012.00300.x',A),
'lar':('Primate Info Net, white-handed gibbon','https://primate.wisc.edu/primate-info-net/pin-factsheets/pin-factsheet-lar-gibbon/',S),
'adw':('Animal Diversity Web, siamang','https://animaldiversity.org/accounts/Symphalangus_syndactylus/',S),
'dance':('Coye et al. 2025, Primates',P+'PMC11735528/',F),
'babbi':('Chappell-Smith et al. 2026, chacma baboons','https://europepmc.org/search?query=Bipedality%20in%20chacma%20baboons%20Gorongosa',A),
'rose76':('Rose 1976, AJPA',D+'10.1002/ajpa.1330440207',A),
'ambo':('Amboseli Baboon Research Project','https://amboselibaboons.nd.edu/about-baboons/from-the-cradle-to-the-grave/','project page'),
'hama':('San Diego Zoo library, hamadryas baboon','https://ielc.libguides.com/sdzg/factsheets/hamadryasbaboon/behavior',S),
'olive':('Primate Info Net, olive baboon','https://primate.wisc.edu/primate-info-net/pin-factsheets/pin-factsheet-olive-baboon/',S),
'tib':('Li et al. 2022, Animals, Table 2',P+'PMC8944434/',F),
'tibplay':('Wright et al. 2018, Zool Res (Tibetan macaque play)',P+'PMC5968856/',F),
'swim':('Arre & Horschler 2021, Behaviour','https://www.danielhorschler.com/docs/Arre,Horschler-2021-Swimming.pdf',F),
'whl':('Zheng et al. 2021, Ecol Evol',P+'PMC8571639/',F),
'fra':('Chen et al. 2020, Folia Primatol',D+'10.1159/000502503',A),
'petru':('Petru et al. 2009, J Comp Psychol, play catalogue','https://www.zoousti.cz/data/clanky/1938/soubory/2009-revisiting-play-elements-and-self-handicapping-in-play.pdf',F),
'grayl':('Primate Info Net, gray langur','https://primate.wisc.edu/primate-info-net/pin-factsheets/pin-factsheet-gray-langur/',S),
'mitt':('Mittermeier 1978, Folia Primatol',D+'10.1159/000155862',A),
'cant':('Cant et al. 2003, J Hum Evol',D+'10.1016/s0047-2484(03)00060-5',A),
'font':('Fontaine 1990, AJPA',D+'10.1002/ajpa.1330820409',A),
'isl04':('Isler 2004, Folia Primatol',D+'10.1159/000078303',A),
'neuf18':('Neufuss et al. 2018, J Zool, quoting Isler 2002','https://kar.kent.ac.uk/67175/','full text; the zoo study is quoted, original not opened'),
'isl05':('Isler 2005, AJPA',D+'10.1002/ajpa.10419',A),
'trad':('Santorelli et al. 2011, PLoS ONE, Table 1',P+'PMC3044143/',F),
'pins':('Primate Info Net, black spider monkey','https://primate.wisc.edu/primate-info-net/pin-factsheets/black-spider-monkey/',S),
}
SRC['air']=('Review of gorilla air sacs and male display citing Schaller 1963, J Lang Evol 2017',)+SRC['air'][1:]
SRC['tibplay']=('Study of play in Tibetan macaques 2018, Zool Res',)+SRC['tibplay'][1:]
C,O,R,N,X,Q='common','occasional','rare','never reported','not found','reported, how often not given'
ALL='all observed behaviour'; LOC='all locomotion'; TL='locomotion in trees'; POS='postures'; DL='locomotion, own division from share of all behaviour'
W='wild'; Z='zoo'
rows=[]
def r(sp,mv,rate,sh,of,who,where,how,src):
    s=SRC[src]; rows.append(dict(species=sp,movement=mv,rating=rate,share=sh,share_of=of,who=who,where=where,how=how,source=s[0],url=s[1],read=s[2]))
# chimp
c='chimpanzee'; g='adults, 16,303 observations'
wh='wild, Gombe and Mahale'
for m,ra,sh,h in [('sit',C,62.4,''),('lie',C,12.1,''),('hang by the arms',O,4.4,'mostly one arm, while feeding on thin branches'),('squat',R,.7,''),('stand upright',R,.3,'')]: r(c,m,ra,sh,ALL,g,wh,h,'hunt16')
r(c,'walk on all fours',C,16.1,ALL,g,wh,'knuckles on the ground; open palm on thin branches','hunt16')
r(c,'walk on all fours',C,81,LOC,'13 adults','wild, Issa Valley','','issa24')
r(c,'walk on knuckles',C,100,'ground walking bouts (1008)','53 chimpanzees','wild, Kibale','every bout on the knuckles','sarr')
r(c,'gallop or run',R,.3,ALL,g,wh,'about 2 % of locomotion (own division)','hunt16')
r(c,'gallop or run',Q,None,None,'all ages; males in charging displays','wild, Mahale','gallop, run on four, three or two limbs are each listed','nish')
r(c,'walk upright',R,.1,ALL,g,wh,'about 0.6 % of locomotion (own division)','hunt16')
r(c,'walk upright',O,1,LOC,'13 adults','wild, Issa Valley','1.7 % in forest, 0.5 % in woodland; 86 % of upright behaviour in trees, 73 % while foraging','issa22')
r(c,'stand upright to reach',O,None,None,'179 upright bouts, all ages; one infant','wild, Bwindi','96 % while feeding, in large trees, never seen on the ground; 0.73 bouts per observation hour','stan')
r(c,'climb up and down trunks and lianas',O,.9,ALL,g,wh,'about 5 % of locomotion (own division)','hunt16')
r(c,'climb up and down trunks and lianas',C,11,LOC,'13 adults','wild, Issa Valley','','issa24')
r(c,'climb down rump first',C,None,None,'all ages','wild, Mahale','listed as common to chimpanzee, bonobo and human','nish')
r(c,'climb down head first',Q,None,None,'all ages','wild, Mahale','listed beside rump first','nish')
r(c,'slide down a pole or trunk',Q,None,None,'all ages','wild, Gombe and Mahale','upright or crouched, all four limbs on the pole','nish')
r(c,'swing hand over hand',R,.1,ALL,g,wh,'"low frequencies"; about 0.6 % of locomotion (own division)','hunt16')
r(c,'swing hand over hand',O,5,LOC,'13 adults','wild, Issa Valley','all hanging locomotion together','issa24')
r(c,'leap and drop',O,None,None,'119 chimpanzees; infants 3.0, juveniles 2.5, adolescents 2.1 times the odds of adults','wild, Ngogo, 348 descents','almost only on the way down, very rare on the way up','risk')
r(c,'carry something',Q,None,None,'all ages','wild, Mahale','walks on three limbs with the object in one hand, or upright with both arms full','nish')
r(c,'swagger upright',Q,None,None,'mainly adult males','wild, Gombe and Mahale','sways from foot to foot, arms held out, before a charging display','nish')
r(c,'charging display with branch dragging',C,None,None,'mainly adult males','wild, known from east to west Africa','runs, drags a branch with one hand, stamps, slaps, throws','nish')
r(c,'play: somersault',Q,None,None,'infants of 3-4 years','wild, Mahale','often, many in a row, while the group travels','nish')
r(c,'play: spin',Q,None,None,'youngsters','wild, Gombe and Mahale','tight circles on all fours or on the feet','nish')
r(c,'play: wrestle and chase',Q,None,None,'young, and adults in Tai','wild and zoo','','nish')
r(c,'scratch',C,None,None,'all','wild','loud long scratch is also a gesture','byrne')
r(c,'drink',C,None,None,'14 years of records','wild, Kanyawara','mostly mouth straight to the stream without a tool; leaf sponge preferred at tree holes','mack')
r(c,'reach out the open hand',C,None,None,'all','wild and zoo','begging gesture in all four great apes','byrne')
r(c,'chest beat',N,None,None,'','wild','not in the chimpanzee gesture list; drumming on objects is','byrne')
r(c,'swing on a liana',Q,None,None,'adult males in display, young in play','wild, Mahale','','nish')
# bonobo
b='bonobo'; z='17 bonobos, 1000 min'
r(b,'walk on all fours',C,98,LOC,'about 18,800 bouts','wild, LuiKotale','','ramos')
r(b,'walk on all fours',C,85,LOC,'adults; juveniles 66, subadults 76','zoo, France','','bonzoo')
r(b,'walk upright',R,.15,LOC,'28 of 18,830 bouts','wild, LuiKotale','','ramos')
r(b,'walk upright',O,3,LOC,'adults; subadults 13, juveniles 11','zoo, France','more when food is handed out','bonzoo')
r(b,'climb up and down trunks and lianas',O,1,LOC,'about 18,800 bouts','wild, LuiKotale','fewer than 500 bouts in trees, so tree movement is probably undercounted','ramos')
r(b,'climb up and down trunks and lianas',O,4,LOC,'adults; juveniles 10','zoo, France','','bonzoo')
r(b,'slide down a pole or trunk',Q,None,None,'46 climbing bouts, 34 of them down','wild, Bolobo','fastest way down large stiff trunks','boncl')
r(b,'swing hand over hand',O,1,LOC,'about 18,800 bouts','wild, LuiKotale','all hanging locomotion together','ramos')
r(b,'swing hand over hand',O,1,LOC,'adults; juveniles 8, indoors 15','zoo, France','all hanging locomotion together','bonzoo')
r(b,'hang by the arms',O,7,POS,'"less than 7 %" in every age; juveniles most','zoo, France','','bonzoo')
r(b,'sit',C,64,POS,'adults; subadults 58, juveniles 65','zoo, France','','bonzoo')
r(b,'lie',C,30,POS,'adults indoors; outdoors 11','zoo, France','','bonzoo')
r(b,'squat',O,4,POS,'adults outdoors; indoors 1','zoo, France','also squat walking, 5 % of adult locomotion','bonzoo')
r(b,'stand upright to reach',O,3,POS,'adults; 17 % indoors when food is given','zoo, France','','bonzoo')
r(b,'leap and drop',O,3,LOC,'juveniles outdoors; adults 0.3','zoo, France','drop 2-4 % indoors','bonzoo')
r(b,'leap and drop',Q,None,None,'','wild, Wamba','"commonly leaps on all fours above and on the ground"','nish')
r(b,'jump straight up from a squat',X,None,None,'','','only known as a trained laboratory test; upright jumps with forward travel exist as a gesture','byrne')
r(b,'gallop or run',Q,None,None,'','wild and zoo','gallop is a listed gesture; running on two legs is listed for Wamba','byrne')
r(b,'swagger upright',Q,None,None,'late adolescent males','wild, Wamba','similar to the chimpanzee swagger','nish')
r(b,'branch dragging',C,None,None,'males','wild, Wamba','more elements than in chimpanzees','nish')
r(b,'play: somersault',R,2,LOC,'juveniles outdoors; subadults 1, adults 0','zoo, France','','bonzoo')
r(b,'play: somersault',N,None,None,'','wild, Wamba','listed as absent there, although zoo bonobos do it','nish')
r(b,'play: spin',Q,None,None,'','zoo','on ropes and as a gesture; "probably absent" at Wamba (Nishida 1999)','spin')
r(b,'play: wrestle and chase',C,None,None,'adults too','zoo','215 play sessions in three months; swinging above the partner, rolling','bontick')
r(b,'scratch',C,None,None,'all','zoo and wild','loud long scratch is a gesture','byrne')
r(b,'reach out the open hand',C,None,None,'all','zoo and wild','','byrne')
r(b,'carry something',Q,None,None,'','wild','on three limbs or upright','sdbon')
r(b,'drink',O,None,None,'5.25 times a month for a whole community','wild, LuiKotale','head down to the stream, sucking; hand once; pod once; moss sponge four times (Lomako)','scoop')
r(b,'drink',R,None,None,'','wild, Wamba','"rarely drink from running or standing water" (Kano)','nish')
r(b,'wade upright',Q,None,None,'','wild','for water plants, waist deep','sdbon')
r(b,'chest beat',N,None,None,'','','not in the bonobo gesture list','byrne')
# gorilla
G='gorilla (western lowland)'; M='gorilla (mountain)'; lo='7 gorillas, 1296 observations in trees'
r(G,'walk on all fours',C,95,'locomotion on the ground','7 gorillas','wild, Loango','','king')
r(M,'walk on fist, back of hand or palm',O,15,'hand contacts on the ground','77 gorillas; nearly 40 % of them did it','wild, Bwindi and Virunga','the other 85 % on the knuckles','thompson')
r(G,'gallop or run',Q,None,None,'silverback in display, young in play','wild and zoo','gallop is a listed gorilla gesture; no share published, short bursts only','byrne')
r(M,'gallop or run',Q,None,None,'silverback','wild','running is one of Schaller\'s nine display elements','air')
r(G,'gallop or run',Q,None,None,'play pattern, solitary or chasing','zoo','','gplay')
r(G,'walk upright',C,13.8,TL,'silverback 15.3, females and blackback 13.3, adolescents 14.2','wild, Loango, in trees','bent legs, often holding on with a hand; not a share of ground walking','king')
r(G,'wade upright',C,None,None,'','wild, Moukabala and Bai Hokou; present at Mondika; never at two mountain sites','','cult')
r(G,'climb up trunks and lianas',C,16.2,TL,'silverback 20.0, females and blackback 15.4, adolescents 16.7','wild, Loango','up and down together 36 % of tree locomotion, about 10 % of all locomotion (own calculation)','king')
r(G,'climb down trunks and lianas',C,20.1,TL,'silverback 28.2, females and blackback 20.9, adolescents 17.5','wild, Loango','','king')
r(M,'climb up trunks and lianas',R,1,LOC,'"less than 1 %" (Tuttle & Watts 1985)','wild, Virunga','Neufuss calls it probably too low: Bwindi gorillas fed in trees on 29 % of days','neuf17')
r(M,'slide down a pole or trunk',C,75,'descents filmed','14 gorillas, adults','wild, Bwindi','feet stay on the trunk, hands move in turn','neuf17')
r(G,'be in the trees',C,19,ALL,'4 females; silverback 12','wild, Mondika','mountain gorillas in the Virungas: females 7, males 2','salmi')
r(G,'climb ropes and poles',Q,None,None,'adult male and adult females','zoo','filmed climbing a rope; the male kept hands and feet on longer and took shorter steps (Isler 2002)','neuf18')
r(G,'swing hand over hand or by the arms',O,12.6,TL,'adolescents 15.0, females 11.3, silverback 8.2','wild, Loango','all upright hanging locomotion','king')
r(G,'hang by the arms',R,None,None,'rare in silverbacks, more in females','wild, Bai Hokou','','remis')
r(M,'hang by the arms',O,None,None,'all ages less than chimpanzees','wild','','doran97')
r(G,'leap and drop',O,1.8,TL,'adolescents 3.1, females 0.7, silverback 2.4 (branch breaking under him)','wild, Loango','young leap in play, above 20 m too','king')
r(G,'sit',C,65,'postures while harvesting fruit (Remis 1995, sit and squat)','','wild','','hunt16')
r(M,'chest beat',O,None,None,'25 silverbacks, 3211 h','wild, Virunga','1.6 per 10 hours, usually risen on two legs','chest')
r(G,'chest beat',O,None,None,'silverback in display, females in both, young in play; 63 cases','wild, Mondika','','salmi20')
r(G,'clap hands',O,None,None,'females and young, never the male; 88 cases','wild, Mondika','','salmi20')
r(G,'splash display',O,None,None,'','wild, Moukabala and Bai Hokou','charges through the water; never seen in mountain gorillas by this survey','cult')
r(M,'splash display',R,None,None,'one subadult, two adults','wild, Bwindi','sweeps and turns the arms in water, up to minutes','water')
r(G,'stand upright to look or reach',Q,None,None,'','wild and zoo','upright stance and rocking are gestures; no share on the ground found','byrne')
r(M,'play: roll downhill',C,None,None,'young','wild, Karisoke; also repeatedly at Bai Hokou','','cult')
r(G,'play: somersault',Q,None,None,'young','zoo; gesture also in the Byrne table','','gplay')
r(G,'play: spin',Q,None,None,'mostly young','zoo and two wild sites','on ropes and lianas, fewer turns than orangutans','spin')
r(G,'play: wrestle and chase',C,None,None,'young, often on the silverback','wild','chase around a tree: customary at Karisoke, repeated at Moukabala, seen at Bai Hokou and Mondika, never at Bwindi','cult')
r(G,'play: slide',Q,None,None,'young','zoo','down hills, trees, rocks','gplay')
r(G,'drink',C,None,None,'','wild, Moukabala; repeatedly at Bai Hokou; present at Mondika','fills cupped hand and drinks; also mouth to water, arm dipped as a sponge','cult')
r(M,'drink',Q,None,None,'','wild','cupped hand never seen at Karisoke or Bwindi; arm as a sponge seen at Karisoke','cult')
r(G,'carry something',X,None,None,'','','three-limbed walking 0.7 % of tree locomotion; purpose not given','king')
r(G,'scratch',X,None,None,'','','loud scratching is not in the gorilla gesture list; ordinary scratching not studied','byrne')
# orang
o='orangutan (Bornean)'; s='orangutan (Sumatran)'
bo='wild, Sabangau'; su='wild, Gunung Leuser'; nb='18,220 observations'; ns='9,961 observations'
for sp,n,w,v in [(o,nb,bo,dict(sit=55.6,lie=4.0,hang=12.4,walk=1.3,climb=2.4,leap=0,bip=.5,br=1.8,cl=6.5,sway=3.1,L=16.4)),(s,ns,su,dict(sit=41.8,lie=8.6,hang=8.0,walk=5.2,climb=7.2,leap=0,bip=2.0,br=1.7,cl=4.0,sway=1.7,L=28.0))]:
    for m,k in [('sit','sit'),('lie','lie'),('hang by the arms','hang')]:
        r(sp,m,C if v[k]>=10 else O,v[k],ALL,n,w,'','hunt16')
    for m,k in [('walk on all fours in trees','walk'),('climb up and down trunks and lianas','climb'),('walk upright in trees','bip'),('swing hand over hand','br'),('clamber with all limbs','cl'),('sway a tree to cross a gap','sway')]:
        q=round(100*v[k]/v['L']); r(sp,m,C if q>=10 else O,q,DL,n,w,f'{v[k]} % of all behaviour','hunt16')
    r(sp,'leap',R,0,ALL,n,w,'0.0 % recorded in the table','hunt16')
r(o,'walk on fist',C,88,'hand contacts on the ground (43 of 49)','both sexes','wild, Gunung Palung, camera traps','rest on the bent palm; knuckles only known from single zoo animals','orl')
r(o,'walk on all fours on the ground',C,87,'locomotion on the ground (67 of 77)','adults and subadults','wild, camera traps','three of them swinging through both arms like crutches','orl')
r(o,'walk upright on the ground',C,10,'locomotion on the ground (8 of 77)','','wild, camera traps','straight hips and knees','orl')
r(o,'stand upright to reach',C,42,'postures on the ground (21 of 50)','','wild, camera traps','often on one leg, holding a trunk','orl')
r(o,'play: somersault',R,1,'one of 77 ground movements','one subadult','wild, camera traps','','orl')
r('orangutan','play: twirl upside down, swing limbs',C,None,None,'most in the first 4 years, almost gone by 6-7','wild, Tuanan and Suaq, 39 young','alone','orplay')
r('orangutan','play: wrestle and chase',O,None,None,'young, later than solitary play','wild','needs a partner, often missing','orplay')
r('orangutan','play: spin',Q,None,None,'','zoo','on ropes, most turns of the apes','spin')
r('orangutan','drink',Q,None,None,'','wild','cupped hand, dripping hand, leaf sponge, leaf scoop, leafy branch','orcul')
r('orangutan','swing on a cut liana',Q,None,None,'','wild','bites through the liana, then swings across a gap','orcul')
r('orangutan','display: push over and ride a dead tree',Q,None,None,'','wild','also branch dragging and throwing','orcul')
r('orangutan','hang and swing on ropes',C,None,None,'7 orangutans','zoo, Apenheul','more with flexible structures','orzoo')
r('orangutan','chest beat',N,None,None,'','','not in the orangutan gesture list','byrne')
r('orangutan','gallop or run',X,None,None,'','','not in the orangutan gesture list and not among 77 ground movements','byrne')
# gibbons
for sp,n,w,v in [('gibbon (white-handed)','873 bouts, 50 h','wild, Malaysia',dict(sit=29.1,hang=46.7,climb=8.6,leap=2.3,bip=1.3,br=12.4,L=24.6)),('gibbon (agile)','742 observations','wild, Malaysia',dict(sit=36.6,hang=19.3,climb=2.8,leap=10.6,bip=0,br=29.3,L=44.2)),('siamang','2582 bouts, 800 h','wild, Malaysia',dict(sit=20.4,hang=32.9,climb=25.4,leap=1.5,bip=2.2,br=17.7,L=46.8)),('siamang','442 observations','wild, second study',dict(sit=24.9,hang=26.5,climb=4.8,leap=0,bip=5.2,br=37.6,L=49.1))]:
    for m,k in [('sit','sit'),('hang by the arms','hang')]: r(sp,m,C,v[k],ALL,n,w,'','hunt16')
    for m,k in [('swing hand over hand','br'),('climb up and down','climb'),('leap','leap'),('walk upright','bip')]:
        q=round(100*v[k]/v['L']); r(sp,m,C if q>=10 else O if q>=1 else R,q,DL,n,w,f'{v[k]} % of all behaviour','hunt16')
    r(sp,'walk on all fours',R,0 if sp!='gibbon (agile)' else 3,DL,n,w,'','hunt16')
r('gibbon (cao vit)','swing hand over hand',C,None,None,'males leap more, females bridge more; 2096 h','wild, China','dominant','cao')
r('siamang','walk upright on the ground',C,None,None,'','wild','usual way on the ground','adw')
r('gibbon (white-handed)','play: wrestle and chase',C,None,None,'young more than adults','wild','','lar')
r('gibbon (white-handed)','drink',Q,None,None,'','wild','cupped hand in tree holes','lar')
r('siamang','drink',Q,None,None,'','wild','dips the hand into tree holes and licks','holes')
r('gibbon (crested)','display: dance',C,None,None,'adult females only','zoo','stiff twitches of rump and limbs','dance')
for m in ['play: somersault','play: spin','climb down, and how','carry something','scratch']: r('gibbon and siamang',m,X,None,None,'','','no page or paper opened gives it','hunt16')
# baboon
B='baboon (olive)'; n='adults, 2087 observations'; w='wild, Gombe'
for m,ra,sh in [('sit',C,57.1),('stand on all fours',C,14.5),('lie',O,3.2),('squat',R,.2)]: r(B,m,ra,sh,ALL,n,w,'','hunt16')
r(B,'walk on all fours',C,95,DL,n,w,'23.2 % of all behaviour','hunt16')
r(B,'gallop or run',O,2,DL,n+'; 10 and 6 % in the two other studies in the table',w,'0.4 to 1.4 % of all behaviour','hunt16')
r(B,'climb up and down',O,2,DL,n,w,'0.5 % of all behaviour','hunt16')
r(B,'leap',R,1,DL,n,w,'0.2 % of all behaviour','hunt16')
r(B,'hang by the arms',R,0,ALL,n,w,'0.0 %','hunt16')
r(B,'swing hand over hand',R,0,ALL,n,w,'0.0 %','hunt16')
r(B,'stand upright to reach',R,None,None,'','wild, Kenya','mostly while feeding','rose76')
r('baboon (chacma)','stand upright to look',O,None,None,'all ages, young most; 231 upright bouts in 12 days','wild, Gorongosa','watching is the main reason; also play and carrying fights','babbi')
r('baboon (yellow)','play: wrestle and chase, swing on vines',C,None,None,'juveniles','wild, Amboseli','chasing also with an object such as a feather','ambo')
r(B,'play: jump into water',Q,None,None,'young','wild, Nigeria','dive from overhanging trees and swim','olive')
r('baboon (hamadryas)','gallop or run',Q,None,None,'','wild','"rocking horse" gallop, as in all baboons','hama')
for m in ['drink, and how','climb down, and how','play: somersault','carry something','scratch']: r('baboon',m,X,None,None,'','','no page or paper opened gives it','hunt16')
# macaque
k='macaque (Tibetan)'; w='wild, Huangshan'
for m,ra,sh,of in [('walk on all fours',C,57.9,LOC),('climb up and down',C,24.9,LOC),('gallop or run',O,7.8,LOC),('leap',O,7.1,LOC),('reach across a gap',O,2.7,LOC),('sit',C,85.8,POS),('stand on all fours',O,9.0,POS),('stand upright',O,1.0,POS)]: r(k,m,ra,sh,of,'all ages; young climb, leap and hang more',w,'','tib')
r(k,'hang by the arms',R,None,None,'young while feeding or playing, never adults',w,'','tib')
r(k,'swing by the arms',R,None,None,'juveniles in play only',w,'','tib')
r(k,'play: wrestle and chase',C,None,None,'infants and juveniles, 283 interactions',w,'rolling, leaping, hanging by the feet and staring as an invitation','tibplay')
r('macaque (rhesus)','play: jump into water and swim',Q,None,None,'juveniles','free-ranging, Cayo Santiago','dive from 3-7 m branches one after another, wrestle in the water','swim')
r('macaque (rhesus, bonnet, pig-tailed)','drink',Q,None,None,'','wild','also from tree holes by dipping and licking the hand','holes')
for m in ['play: somersault','carry something','scratch','climb down, and how','walk upright']: r('macaque',m,X,None,None,'','','no page or paper opened gives a share','tib')
# langur
for m,ra,sh in [('leap',C,47.9),('climb up and down',C,40.1),('walk on all fours',O,7.1),('gallop or run',O,4.8),('reach across a gap',R,.03)]: r('langur (white-headed)',m,ra,sh,LOC,'all ages','wild, limestone hills, Guangxi','','whl')
r('langur (white-headed)','sit',C,83.1,POS,'all ages','wild, Guangxi','','whl')
for m,ra,sh,of in [('leap',C,38.4,LOC),('walk on all fours',C,31.2,LOC),('climb up and down',C,25.1,LOC),('gallop or run',O,5.3,LOC),('sit',C,92.1,POS),('stand upright',O,3.7,POS),('hang by the arms',R,.2,POS)]: r("langur (Francois')",m,ra,sh,of,'','wild, Nonggang','','fra')
r('langur (dusky)','leap',C,30,DL,'975 bouts','wild, Malaysia','17.9 % of all behaviour','hunt16')
r('langur (banded)','swing hand over hand',O,3,DL,'1267 bouts','wild, Malaysia','2.1 % of all behaviour','hunt16')
r('langur (Hanuman)','walk and run on the ground',C,None,None,'','wild','"running is preferred to walking"','grayl')
for m in ['play: somersault','play: flip in the air','play: roll on the ground','play: swing on branches','play: bounce on all fours','play: hang by the arms']: r('langur (Hanuman)',m,Q,None,None,'infants to subadults, more than 5000 min filmed','wild, Bhangarh','','petru')
r('langur (Hanuman)','play: hang by the feet',N,None,None,'','wild, Bhangarh','not seen in langurs, seen in guenons','petru')
r('langur (Hanuman)','drink',O,None,None,'','wild','most water comes from food','grayl')
r('langur (Himalayan)','drink',Q,None,None,'','wild','dips the hand into tree holes','holes')
# spider
a='spider monkey'
r(a,'walk on all fours in trees',C,None,None,'','wild, Panama and Surinam','one of three common ways to move','mitt')
r(a,'swing hand over hand, tail helping',C,None,None,'','wild, Ecuador','full strides, more than woolly monkeys','cant')
r(a,'clamber with all limbs',C,None,None,'','wild, Panama and Surinam','most important while feeding','mitt')
r(a,'leap and drop',O,None,None,'','wild, Panama and Surinam','listed, not among the common ones; the captive study finds more dropping than in squirrel monkeys','mitt')
r(a,'walk upright',O,None,None,'','wild, five sites','customary at one, present at three, never seen at one','trad')
r(a,'hang by tail and arms or tail alone',C,None,None,'','wild','main feeding posture with sitting','mitt')
r(a,'climb trees and ropes',Q,None,None,'','zoo','filmed on thin trees, thick trees, upright and slanted ropes','isl04')
r(a,'sit',C,None,None,'','','sitting and hanging both frequent','mitt')
r(a,'drink',Q,None,None,'','wild, five sites','differs by site: head only, dribbled from the hand, licked off the palm','trad')
r(a,'drink from the ground',O,None,None,'','wild','customary at one site, never seen at two','trad')
r(a,'play on the ground',O,None,None,'','wild','repeatedly seen at two of five sites','trad')
r(a,'display: shake branches',O,None,None,'mostly males','wild','','trad')
for m in ['play: somersault','play: wrestle and chase, share','carry something','scratch','gallop on the ground']: r(a,m,X,None,None,'','','no page or paper opened gives it','trad')
for x in rows:
    if x['rating']==X and x['how'].startswith('no page'): x.update(source=None,url=None,read=None)
json.dump(rows,open('control/ape_movement/movements/primate_repertoire.json','w'),indent=1,ensure_ascii=False)
print(len(rows),collections.Counter(x['rating'] for x in rows)); 
