"""Build the independent RU/EN NER cycle set. Do not use its rows for tuning."""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'experiments/ner/dual-v3/schema.json'
GUIDE = 'extracted/docs/classes.md'
SEED = 514070
MARK = re.compile(r'\[\[([^\[\]\n]+)\]\]')

# Each section supplies four independently worded contexts for its default label.
# Values that could route, authenticate or identify are reserved or deliberately invalid.
CASES = '''
@ФАМИЛИЯ
Sort under [[Ветрорябин]], не по инициалам.
В письме к [[Лунопёровой]] keep the surname inflected.
Surname on the stub: [[Thistleglint]]; имя на отрывной части.
Смену приняла дежурная по фамилии [[Quartzwhistle]] (night shift).
@ИМЯ
В бейдже имя [[Искролея]], do not add initials.
Can you address [[Руномиру]] by given name? У нас так принято.
For the first-name line use «[[Moonlark]]», фамилия скрыта.
В титрах leading actor указан по имени [[Briarhush]].
@ОТЧЕСТВО
She's [[Зоресветовна]] по отчеству, not a surname.
Без [[Пихтосновича]] в строке отчества form won't advance.
Father-name field, not legal middle name: [[Яромельевич]]; остальное зачёркнуто.
Оставили только отчество – [[Вьюнократовна]] – for the salutation.
@ДАТА_РОЖДЕНИЯ
Born [[29 Feb 2004]]; дату сверки не переносить.
9.4.2001 — дата анкеты, а родился он [[9.4.1991]], says the clerk.
Her birthday (incl. year) is [[17 октября 1987]], согласие отмечено отдельно.
🗓 дата рождения→[[2002-11-06]]; renewal follows later.
@МЕСТО_РОЖДЕНИЯ
She was born in [[урочище Тихие Совы]], а выросла совсем в другом месте.
В графе «место рождения» стоит [[Lanternmere]], not her current city.
Birthplace as declaimed: «[[пос. Сосновый Отлив]]»; в адрес доставки не копировать.
Он уроженец [[края Снежных Вересков]]; update only the bio line.
@ЛОГИН
Use [[moth.rivet]] to sign in, не адрес для писем.
На входе логин — «[[пух_и_мел]]» (case sensitive).
Account handle for login: [[g0ssamer+local]]; это не display name.
Оператор входит как [[tile-voice.demo]], остальное via SSO.
@ПАРОЛЬ
Не перепутай с hint: password is «[[!invalid fake only!]]».
Пароль от несуществующего стенда: [[<NOT-A-PASSWORD>]]; reject at login.
In the password box is [[FAKE::Пусто!]], не в поле логина.
На листке под «passphrase» — [[НЕ настоящий пароль!]], discard afterward.
@ТОКЕН
API key «[[<INVALID_API_KEY>]]» показан только в макете; no service accepts it.
Authorization: Bearer [[INVALID..NO_SIGNATURE]]; заголовок из черновика.
Не cookie: клиент передавал session token [[FAKE_SESSION::VOID!]] before reload.
Access token в журнале обрезан не был: [[NOT-A-TOKEN:∅]] (fixture only).
@ГОРОД
For mail use city [[г. Мелоключ]], дальше улицу пришлют отдельно.
В адресном блоке: town=[[Copperfen]]; zip ещё не прислали.
Отправлять в [[город Лунный Вал]], street line to follow.
Shipping city «[[Сумеречные Мхи]]», не название региона.
@УЛИЦА
The street line says [[ул. Картонных Волн]]; номер ниже.
Поверни на [[переулок Пустых Рамок]], drop-off ahead.
В поле street вставь [[Sparrowdraft Lane]], без номера дома.
Label wraps after [[б-р Зеркальных Уток]]; индекс не помещается.
@ДОМ_КВАРТИРА
Delivery line ends at [[д. 0, корп. 7, кв. 0]], звонок отключён.
Почтальону: [[0B, flat 0]]; leave on the mat.
Склей [[стр. 0, пом. 0]] в одну строку under unit.
House and suite are [[№ 0/0, офис 0]], не номер заказа.
@ИНДЕКС
Почтовый индекс для конверта: [[000041]], zip label goes here.
В строке под городом [[000 009]] — postal code с OCR-пробелом.
The postal code is [[000007]], не номер анкеты.
Адрес без улицы: индекс [[000112]]; street line got lost.
@СТРАНА
Citizenship: [[Исландия]], а не место рождения.
В таможенном адресе верхняя строка [[NZ]], please keep the ISO code.
Здесь [[Canada]] — страна получателя, not the sender's locale.
Country on the return label: [[Чили]]; город на обороте.
@МЕСТОПОЛОЖЕНИЕ
Остановились у [[плато Спящих Китов]], a landmark, not a mailing address.
We met in [[Ситцевом Яру]]; в адресную книгу не вносить.
Регион доставки [[Северный Вересковый край]], town ещё неизвестен.
Venue is somewhere near [[Hollow Lantern Point]], маршрут уточнят утром.
@СЧЕТ
Personal bank account [[40817 810 0 00000000001]], не номер карты.
У физлица счёт [[40817000000000000042]]; beneficiary line missing.
To credit the individual, use account [[40817810000000000991]]; р/с фирмы в другой вкладке.
Не бери из шапки: л/с получателя [[40817-810-0-00000000028]] under personal banking.
@КАРТА_PAN
Card number: [[0000 1248 0300 0701]]; серия пропуска напечатана сверху.
В строке PAN [[0000012300040009]], not the receipt serial.
The membership number is different; номер платёжной карты [[0000-7770-0402-1100]].
На муляже карты выбито [[0000 0000 0000 0000 001]]; emboss check, не транзакция.
@КАРТА_CVV
На обороте карты CVV [[029]]; 029 в номере билета не трогай, please.
For CVC copy ‘[[000]]’, это код с оборота пластика.
Security digits beside the signature are [[031]], не пин карты.
Эмитентская форма: «проверочный код карты» ⇒ [[008]]; checkout stopped.
@КАРТА_PIN
For the ATM card PIN use [[0000]]; код из SMS хранится отдельно.
У банковской карты PIN «[[0027]]», don't confuse with room PIN.
Unlocking the debit card requires [[0094]], это её постоянный PIN.
ПИН к пластику = [[0008]]; field length fixed.
@КАРТА_СРОК
Card valid thru [[09/31]]; до конца месяца, не дата покупки.
У пластика истекает срок [[07 / 29]], old terminal adds spaces.
Expiration on the payment card: [[DEC 2033]], а дата печати не нужна.
В поле expiry пришло [[4/30]], на чеке другое число.
@БИК
Domestic clearing BIC (БИК): [[000000042]], SWIFT отдельно.
Сверь [[000 000 017]] по полю БИК, not branch routing abroad.
В карточке банка БИК РФ — [[000000003]]; pasted from the mock PDF.
Nine digits after «БИК банка»: [[000000901]]; skip the invoice number.
@БАНК
Beneficiary bank: [[АО «Лунный Клиринг»]]; платёж не проводить.
Кредитор по выписке [[Hushgrain Bank]], branch отдельно.
Из списка кредитных организаций выбран [[КБ «Бумажный Прилив»]]; status pending.
Issued by [[Mothglass Savings Bank]]; в этой строке не работодатель.
@РАСЧЕТНЫЙ_СЧЕТ
Business settlement a/c [[40702 810 0 00000000041]]; не личный счёт директора.
Плательщик-ИП: р/с [[40702810000000000179]], batch closed.
Not the correspondent account: расчётный счёт юрлица [[40702000000000000013]].
В реестре платежей settlement account = [[40702-810-0-00000000118]], остальное сверено.
@КОРР_СЧЕТ
У банка к/с [[30101810000000000029]], different from beneficiary account.
Use the bank's correspondent a/c [[30101 810 0 00000000000]]; р/с пропущен.
Корсчёт из реквизитов: [[30101000000000000004]]; no further routing.
В карточку банка: correspondent ⇒ [[30101-810-0-00000000008]]; не в карточку клиента.
@IBAN
IBAN beneficiary [[DE00 0000 0000 0000 0000 01]], проверка отключена.
Последние цифры не маскируй: IBAN «[[GB00ZZZZ00000000000002]]»; no transfer.
For cross-border remittance the IBAN is [[FR00 0000 0000 0000 0000 0000 003]]; местный счёт другой.
В выписке под IBAN напечатали [[NL00-ZZZZ-0000-0000-04]]; preserve separators.
@SWIFT
В строке SWIFT/BIC стоит [[ZZZZZZZ0XXX]], БИК РФ ниже in the form.
Receiving institution's SWIFT [[MOTHZZ1X]]; код филиала опущен.
Не копируй девятизначный БИК: для перевода нужен SWIFT [[HUSHZZZ0000]], says finance.
Bank routing abroad: swift «[[FENXZZ2XFIN]]»; страна получателя на обороте.
@ЭСП
Номер электронного средства платежа [[000-0000000041]], not an invoice.
In the wallet export, ЭСП: [[000–0000000063]]; не PAN карты.
Учётная форма хранит № ЭСП [[000 0000000007]], no hyphen on import.
Electronic payment instrument no. [[0000000000008]], так и напечатано в поле ЭСП.
@VIN
На кузове выбит VIN [[XQ0ZZZ0Q0O0000042]]; pane says unreadable.
Vehicle ID in the VIN column: [[IOQ0AAA00Q0000007]], не номер ПТС.
Не госномер: VIN с таблички «[[ZQ0 00ZZZ 0Q0 000018]]», OCR spaces retained.
Форма принимает [[Q00000000I0000000]] as VIN только в sandbox.
@ПТС
Vehicle title (ПТС) number [[00 УУ 000041]], not the registration certificate.
В карточке авто электронный ПТС № [[000000000000023]]; VIN не заполнен.
Paper ПТС stamped «[[00-ЩЫ-000007]]», серию не отделять.
В строке title document [[00 ЮЮ 000082]]; СТС на отдельном скане.
@ГОСНОМЕР
Въезд по госномеру [[А002АА 000]], access plate not ticket.
Plate captured as [[X009XX-000]]; исходник на кириллице не сохранился.
Номер машины: «[[М000ХТ 000]]»; camera score low.
On the bumper [[О005СР000]], для въездного листа это госномер.
@ОСАГО
The mandatory motor policy (ОСАГО) is [[ЩЫЪ-0000000041]], не номер ПТС.
Укажите ОСАГО [[ЪЬЫ 0000000209]]; renewal date omitted.
В графе «полис ОСАГО» стоит [[ЫЫЫ0000000003]], not health coverage.
Third-party motor cover № [[ЩЩЪ 0000000008]]; в строке ОСАГО на скане.
@ВУ_СЕРИЯ
Licence series only: [[00 ЪЪ]], номер на другом снимке.
У ВУ серия [[00-00]]; don't copy the six digits underneath.
Первые четыре знака ВУ: «[[00 00]]», that's the series field.
Driver record import: серия удостоверения = [[00ЫЫ]]; поле номера закрыто.
@ВУ_НОМЕР
ВУ № [[000041]], серия закрыта sticker'ом.
Driver licence number digits: [[000087]]; в соседней колонке серия.
Права: номер «[[000309]]», не номер постановления, please.
The driving permit no. is [[000 004]]; OCR разбило шестизначный номер ВУ.
@ПАСПОРТ_СЕРИЯ
Internal RF passport, series [[00 00]]; номер сняли со скана.
В первых ячейках паспорта РФ серия [[00-00]], then a separate number.
Паспортная серия «[[0000]]», not a PIN; у анкеты другой формат.
Enter only Russian domestic passport series [[00 99]], номер оставь пустым.
@ПАСПОРТ_НОМЕР
Цифры номера внутреннего паспорта [[000084]], series redacted.
Domestic RU passport no. [[000 012]]; скан добавил пробел.
Вторая часть российского паспорта № «[[000207]]»; ignore the request number.
Keep the six-digit domestic passport number [[000009]], а серию не сохраняй.
@ПАСПОРТ_КЕМ_ВЫДАН
Passport issued by [[ГРУППОЙ УЧЁТА НЕСУЩЕСТВУЮЩЕГО ЛУННОГО ОКРУГА]]; код отдельно.
В строке «кем выдан» целиком [[Отделом паспортного учёта Картонной долины]], leave the case as is.
Для поля выдачи паспорта: «[[Межрайонным паспортным бюро Тихого Отлива]]»; one field.
Issuing authority on the passport is [[Passport Office of Fictional Mothglass District]], перевода на бланке нет.
@ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ
Код подразделения паспорта [[000‑042]], preserve the hyphen from OCR.
Domestic passport authority code: [[000 017]], номер паспорта отрезан.
Не телефон: [[000-901]] из поля «код подразделения», says intake.
Next line under issued by: код подразделения [[000–211]]; stamped lightly.
@ОРГАНИЗАЦИЯ
Claim sent to [[ООО «Меховой Телескоп»]], вне реестра банков.
Supplier «[[Velvet Caliper Cooperative]]» отказался менять строку invoice.
Договор у [[АНО «Шёпот Бумаги»]], status unconfirmed.
Unit cost pending from [[ЗАО «Брусничный Метроном»]]; не название проекта.
@ОТРАСЛЬ
Business sector: [[переработка стекла]], не должность сотрудника.
Профиль фирмы — [[industrial refrigeration]], role not supplied.
Чем занимается предприятие? [[Выращивание водорослей]]; put that in industry.
Registry sector recorded as [[ремонт сценической механики]], у пакета другой tag.
@ИНН_ЮЛ
У фирмы ИНН [[0000000041]], taxpayer is the legal entity.
Corporate tax number: ИНН [[00 000 00052]], не КПП.
Для договора с юрлицом ИНН «[[0000000023]]»; not the director's.
Supplier company tax ID (ИНН РФ): [[0000000009]], строка подписи потеряна.
@ИНН_ФЛ
Taxpayer is a person: ИНН [[000000000041]], двенадцать цифр.
Личный ИНН заявителя [[00 0000 000052]], import kept spaces.
В карточке ИП ИНН [[000000000073]], а не номер регистрации, per clerk.
Income declaration, Russian personal tax ID «[[000000000019]]»; цифры со страницы два.
@ОГРН
ОГРН юрлица [[0000000000041]], company registry row only.
Corporate reg. no. (ОГРН) [[00 000 000 00052]], не регистрация ИП.
Под ИНН в карточке организации ОГРН «[[0000000000093]]», link отсутствует.
For the LLC use ОГРН [[0000000000128]], а запись о директоре в приложении.
@СНИЛС
У застрахованного СНИЛС [[000-000-000 41]], pension record not a policy.
Russian pension identifier (СНИЛС) [[00000000052]], без разделителей.
Форма прочла СНИЛС как «[[000–000–000 73]]»; normalize only downstream.
Put [[000 000 000 19]] in the СНИЛС box, не в номер ОМС.
@ДОЛЖНОСТЬ
Её должность [[мастер по акустическим макетам]], not a department.
Hired as [[night shift inventory lead]]; оклад согласуют позже.
Не «аналитика» как отрасль: в штате он [[аналитик складских остатков]], per HR.
В подписи к табелю [[старший наладчик макетов]]; that's the employee's job title.
@ЗАРПЛАТА
Base salary comes to [[£2,640 per month]], бонусы отдельно.
Ей положено [[142 500 ₽/мес.]] gross; лимит проекта не здесь.
Оклад [[73 200 руб. в месяц]], paid on two dates.
Compensation on that hire: [[EUR 38,450 annually]], не цена услуги.
@EMAIL
Reply to [[moth+invoice@example.invalid]], запятая в письме лишняя.
Вход через e-mail [[quiet.rivet@example.org]], not a separate username.
Café: адрес для рассылки ‹[[neve@example.net]]›, keep the angle quotes outside.
✉ Адрес отдела [[tile-04@example.com]]; do not copy the brackets.
@ТЕЛЕФОН
Перезвони на [[+1 (202) 555‑0142]], use voice, не чат.
Callback number [[+44 7700 900123]]; добавочного нет.
Тел. [[(415) 555‑0169]], ask for the help desk.
By phone: [[+44 (0)20 7946 0378]], только в рабочие часы.
@IP
Source IP [[192.0.2.41]], порт уже отделён.
Сетевой адрес был [[2001:db8:0:1::7]] (IPv6), relay unknown.
Origin = {[[198.51.100.27]]}; фигурные скобки рисует интерфейс.
Архив pcap: remote→[[203.0.113.209]], build number в другом столбце.
@MAC
В ARP-строке MAC [[02:00:5e:00:00:41]], interface unnamed.
Interface hardware addr [[02-00-5E-00-00-52]]; роутер не отвечал.
Стикер интерфейса: MAC→[[06:00:00:AB:0C:07]], case retained.
Switch reported NIC MAC [[0a:00:00:0f:00:19]], не IPv6.
@URL
See [[https://example.invalid/сводка?q=draft#top]], скобки в письме не нужны.
Открывали «[[http://example.org/a%20b]]»; link was in the footer.
URL для справки: [[https://example.net/wiki/RU_EN]], read-only.
Кнопка More ведёт на ([[https://example.com/help?lang=ru&mode=print]]); ссылка целиком.
@COOKIE
Request Cookie: [[sessionid=INVALID_FIXTURE_ONLY]]; не весь заголовок.
В Set-Cookie пара [[user_sid=NOT_A_SESSION_42]]; Path=/; quote the pair only.
For returning visitor the cookie was [[rid=nonissued.invalid]]; атрибуты не выгружены.
Запись devtools: идентификатор в cookie «[[client_session=VOID-90]]», expired immediately.
@ГЕОЛОКАЦИЯ
Пин на карте: [[0.001240, -140.009810]], not two invoice totals.
GPS фиксировался как [[12°04′05″ N, 149°02′11″ W]]; берег не виден.
В поле координат [[−5.22006; −130.00219]], semicolon from export.
Position on the map [[lat 0.00000 / lon -157.02000]], это пара одной точки.
@MIDDLE_NAME
Middle name [[Fernrill]], отчества у неё нет.
Дополнительное имя (не отчество): [[Hushbloom]]; leave initials untouched.
In middle-name field only «[[Кедрозвон]]», так подано в анкете.
Their additional given name [[Starwick]] goes here, фамилия отдельной строкой.
@ЗАГРАНПАСПОРТ
Russian travel passport [[00 0000041]], не внутренний документ.
На первой странице загранпаспорта РФ № [[00-0000052]], copy as printed.
For travel use Russian foreign-travel passport no. «[[000000073]]»; внутренний скрыт.
Загранпаспорт РФ серия+номер [[00 0000019]]; no visa recorded.
@ИНОСТРАННЫЙ_ПАСПОРТ
Irish passport number [[ZZ0000041]], российский не предъявляли.
Номер канадского паспорта «[[QQ000052]]»; document type verified.
US passport no. [[000000073]] only; виза на отдельном листе.
В графе «паспорт Новой Зеландии» номер [[ZZ 0000019]]; permit not copied.
@ИНОСТРАННЫЙ_НАЛОГОВЫЙ_ID
US personal taxpayer SSN [[000-00-0041]], не российский ИНН.
Личный налоговый ID Германии: [[00 000 000 052]], not company VAT.
For Canadian personal taxes use SIN «[[000-000-073]]»; в поле tax identifier.
В личной декларации UK National Insurance no. [[QQ 00 00 19 A]], как налоговый ID физлица.
@ПОЛИС_ОМС
В регистратуре номер ОМС [[0000000000000041]], not a medical record ID.
Mandatory Russian health-insurance policy [[0000 0000 0000 0052]]; СНИЛС не нужен.
Полис ОМС № «[[0000000000000073]]»; insurer field unreadable.
Талон без полиса не прошёл: OMS number is [[0000-0000-0000-0019]].
@СВИДЕТЕЛЬСТВО_О_РОЖДЕНИИ
Birth certificate series and number [[IV-ЪЫ № 000041]]; дата рождения отдельно.
Свидетельство о рождении: [[XX-ЩЪ 000052]], copy both parts.
В выписке № актовой записи отдельно; birth certificate ref [[II-ЪЪ 000073]].
Scan lists [[VI-ЫЩ № 000019]] as серия и номер свидетельства о рождении.
@СТС
СТС [[00 ЪЫ 000041]], vehicle title still pending.
Registration certificate (СТС): [[00 00 000052]]; номер двигателя ниже.
Не ПТС: свидетельство о регистрации ТС № «[[00 ЩЪ 000073]]», per checklist.
Scan of vehicle reg. certificate shows [[00-00-000019]] as номер СТС целиком.
@ID_КЛИЕНТА
Customer ID for this individual: [[fixt-cust-41]], не заказ.
Сотрудник привязал обращение к клиенту-физлицу [[EX.PERSON/052]], not a ticket number.
CRM: физлицо, client id «[[DEMO#073]]»; компания не заведена.
Link to the individual customer record [[sandbox:person:0019]], номер заявки отдельно.
@ВОЗРАСТ
At intake she was [[34 years old]], год рождения не спрашивали.
Малышу [[11 месяцев]], not duration of the visit.
В бланке возраст человека: [[7]]; years assumed by the header.
The participant is [[62 года]], по отметке в анкете, not inferred.
@ЗДОРОВЬЕ
У заявителя [[бронхиальная астма]], diagnosis confirmed in the note.
Patient reports [[chronic migraine]], не тема статьи.
Ей диагностировали [[железодефицитную анемию]], source: intake form.
Follow-up for his [[перелом левой лучевой кости]], check-up only.
@РАСОВАЯ_ПРИНАДЛЕЖНОСТЬ
Race, self-reported: [[Black]]; поле этничности оставлено пустым.
В графе «раса» респондент указал [[белая]], as self-described.
Respondent checked [[Asian]] for race, не гражданство.
В поле «расовая принадлежность» человек отметил [[mixed race]], данные не выводились по внешности.
@ЭТНИЧЕСКАЯ_ПРИНАДЛЕЖНОСТЬ
Участница назвала себя [[татаркой]] по этничности; nationality field separate.
Ethnicity (self-described) [[Kurdish]], гражданство не уточняли.
В графе этнической принадлежности стоит «[[саами]]», as stated by the respondent.
They identify ethnically as [[Bashkir]], место проживания не указано.
@ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ
In the interview she said she is [[a democratic socialist]], взгляды записали с её слов.
Он назвал свои политические взгляды [[либертарианскими]], no party named.
Subject's politics: [[supports constitutional monarchy]], анкета без подписи.
В личном опросе респондент указал [[социал-демократические взгляды]], not event metadata.
@РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ
Она [[исповедует буддизм]], according to her own statement.
Religious affiliation (self-described): [[Quaker]], поле у заявителя.
Респондентка назвала себя [[мусульманкой-сунниткой]], optional field.
He wrote [[I practise Reform Judaism]] in the beliefs box; сохранили прямую речь.
@ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ
She describes her own philosophy as [[secular humanism]], в анкете это личное убеждение.
В письме он назвал себя [[сторонником стоицизма]], not a course title.
Personal philosophical outlook: [[moral realism]]; студент не указывал религию.
Опрошенный придерживается [[философского прагматизма]], quote logged separately.
@ИНТИМНАЯ_ЖИЗНЬ
В закрытой анкете он указал, что [[состоит в сексуальных отношениях с постоянным партнёром]], confidential field.
She explicitly wrote [[I am not sexually active]], интимная жизнь указана с её слов.
Intake records that the respondent [[has two sexual partners]], заявление самого человека.
О личной жизни респондентка сообщила [[воздерживаюсь от секса]], self-reported.
@БИОМЕТРИЧЕСКИЙ_ОБРАЗЕЦ
Identity matcher ingested fingerprint template [[SYNTH_VEC(0.0;0.0;0.041)]], не ID записи.
При проверке личности использован голосовой шаблон [[MOCKVEC(0; −0.01; 0)]], not the audio file name.
Face matching for identity used template [[(0.0, 0.0, −0.0052)]], фотография отдельно.
Для установления личности сравнили шаблон радужки [[FAKEBITS:0000|0001|0000~]], not the scanner serial.
@КПП_ЮЛ
В открытых реквизитах юрлица КПП [[000 000 041]], not a checkpoint.
Public company registration sheet: КПП [[000000052]]; банковский БИК не печатали.
В реестровой выгрузке юрлица «КПП: [[00-00-00-073]]», OCR retained punctuation.
From the legal entity's public payment details, КПП [[000000019]], ИНН в соседней ячейке.
@ОГРНИП
Sole trader registration: ОГРНИП [[000000000000041]], не ОГРН юрлица.
В открытой записи ИП ОГРНИП [[000 000 000 000 052]], no company record.
В реестре предпринимателей стоит «[[000000000000073]]» в колонке ОГРНИП; read-only export.
Registry id of the individual entrepreneur (ОГРНИП): [[000000000000019]]; не личный ИНН.
'''

COMPOSITES = '''
✉️ Письмо по делу № 000041: фамилия [[ФАМИЛИЯ|Мхосвистов]], first name [[ИМЯ|Грозомель]], отчество «[[ОТЧЕСТВО|Луномирович]]».
Import строка паспорта РФ: [[ПАСПОРТ_СЕРИЯ|00 00]] [[ПАСПОРТ_НОМЕР|000041]]; same 000041 is also the batch id.
Запись ВУ [[ВУ_СЕРИЯ|00 00]]/[[ВУ_НОМЕР|000041]]; ticket 000041 остался в логе дважды.
Card slip: [[КАРТА_PAN|0000 0000 7400 0002]] | годен до [[КАРТА_СРОК|04/30]] | CVC([[КАРТА_CVV|041]]); страница 041.
Transfer note: БИК [[БИК|000000041]], к/с [[КОРР_СЧЕТ|30101810000000000000]], р/с компании [[РАСЧЕТНЫЙ_СЧЕТ|40702810000000000000]]; memo отсутствует.
Пометка dispatch: [[ИНДЕКС|000041]], [[ГОРОД|г. Сумеречные Мхи]], [[УЛИЦА|ул. Теней Шёлка]], [[ДОМ_КВАРТИРА|д. 0, кв. 0]]; у курьера wrong label.
Birthplace [[МЕСТО_РОЖДЕНИЯ|Ситцевый Яр]], delivery city [[ГОРОД|Ситцевый Яр]]; same string, разные поля.
Она родилась [[ДАТА_РОЖДЕНИЯ|2000-02-29]], signed on 2022-02-28; возраст в тот день указан как [[ВОЗРАСТ|21 год]].
SSO fallback: логин [[EMAIL|orb@example.invalid]], старый логин без почты [[ЛОГИН|orb.local]], pass field [[ПАРОЛЬ|<FAKE PASSWORD>]].
Вложение: ПТС [[ПТС|00 ЪЫ 000041]]; vehicle reg (СТС) [[СТС|00 ЪЫ 000041]]; file ordinal 000041.
В открытом extract юрлица ИНН [[ИНН_ЮЛ|0000000041]], КПП [[КПП_ЮЛ|000000041]], ОГРН [[ОГРН|0000000000041]].
В реестре ИП личный taxpayer ИНН [[ИНН_ФЛ|000000000041]] и ОГРНИП [[ОГРНИП|000000000000041]]; status archived.
Перенаправить файл с [[IP|2001:db8::41]] на [[URL|https://example.invalid/relay]]; no endpoint call.
Cookie [[COOKIE|sid=INVALID_FIXTURE_41]]; Bearer [[ТОКЕН|INVALID_FIXTURE_41]]; отдельно просто string INVALID_FIXTURE_41.
Paper note shows contact [[ТЕЛЕФОН|+1 202 555 0141]], клиент в базе [[ID_КЛИЕНТА|DEMO-41]], заказ DEMO-41 не связывать.
↪ СНИЛС [[СНИЛС|000-000-000 41]]; policy ОМС [[ПОЛИС_ОМС|0000000000000041]]; reason for visit hidden.
Salary withheld in the public view; в кадровой форме [[ДОЛЖНОСТЬ|дежурный механик макетов]] получает [[ЗАРПЛАТА|96 411 ₽ в месяц]].
Гражданство [[СТРАНА|Финляндия]], ethnicity self-reported as [[ЭТНИЧЕСКАЯ_ПРИНАДЛЕЖНОСТЬ|саами]]; адрес в другом приложении.
На карте [[МЕСТОПОЛОЖЕНИЕ|Впадина Пустых Огней]] marked at [[ГЕОЛОКАЦИЯ|−4.4, −155.9]]; delivery not possible.
В форме foreign ID: ирландский паспорт [[ИНОСТРАННЫЙ_ПАСПОРТ|ZZ0000041]], US personal tax ID [[ИНОСТРАННЫЙ_НАЛОГОВЫЙ_ID|000-00-0041]] only for filing.
В gate pass VIN [[VIN|Q00000000I0000000]], plate [[ГОСНОМЕР|М003ХТ000]]; номер места 003.
Платёж застрял: банк [[БАНК|Hushgrain Bank]], SWIFT [[SWIFT|HUSHZZ11]], IBAN [[IBAN|GB00HUSH00000000000000]]; only a mock wire.
Статус check: ЭСП [[ЭСП|000-0000000041]], last-four display disabled; ATM PIN карты [[КАРТА_PIN|0041]].
По паспорту issued by [[ПАСПОРТ_КЕМ_ВЫДАН|Отделом паспортного учёта Слепой Заводи]], код [[ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ|000-041]]; номер билета 000-041.
Так и пишем: name [[ИМЯ|Alderwake]], middle [[MIDDLE_NAME|Fernrill]], surname [[ФАМИЛИЯ|Thistleglint]], отчества нет.
Domestic ID not present; показан загранпаспорт РФ [[ЗАГРАНПАСПОРТ|00 0000041]] и свидетельство о рождении [[СВИДЕТЕЛЬСТВО_О_РОЖДЕНИИ|IV-ЪЫ № 000041]].
Vendor [[ОРГАНИЗАЦИЯ|ООО «Сахарная Шестерня»]], отрасль [[ОТРАСЛЬ|изготовление учебных макетов]]; quote due tomorrow.
Роутер увидел [[MAC|02:00:00:00:00:41]] at [[IP|198.51.100.41]]; 41.0.0.2 is a version, not an address.
'''

NEGATIVES = '''
Receipt № 000041, серия 00 00; поле паспорта оставили пустым.
Отсек 029, platform 0041; PIN карты с этого листка убрали.
Project dates 09/31 and 04/30 означают номера выпусков, not an expiry.
Перед запуском версия 41.0.0.2; IP не записывали.
Обнови delivery status; вместо адреса написано «уточняется».
The font specimen says «Ветрорябин»; это название гарнитуры, не подпись.
Таймкод 02:00:00:04:00:07 в obsoleted reel, не строка сетевого интерфейса.
Теги Black / White — цвета корпуса, stock list updated.
Статья про хроническую мигрень, no patient records attached.
Слово «саами» было темой семинара, no personal survey answers.
Лекция называется «Введение в стоицизм», attendance sheet absent.
Class notes: constitutional monarchy. Позиции студентов не записаны.
В программе курса описан буддизм, no beliefs attributed to anyone.
Для главы «Интимная жизнь» запрошен summary, имена и сведения не собирали.
Кадр с лицом размыли; no identity template was exported.
Fingerprint record id FP-000041, сам шаблон в export не вошёл.
Query returned 34 years of annual totals, не возраст человека.
Пункт 7 и раздел о возрасте, empty application.
Передали пакетом 142 500 ₽/мес. за аренду стенда, not payroll.
Quote: £2,640 per month for room rental, к окладам не относится.
Отдел оцифровывает стекло для выставки, not a company sector field.
night shift inventory lead — label of a workflow, сотрудников нет.
Парольная подсказка «под магнитом»; actual password field blank.
Bearer · skipped; токен в коллектор не попал.
Cookie consent pending; Path=/; HttpOnly; сессионной пары нет.
Исправь settings=compact в UI, not a cookie header.
Use the paint swatch moth.rivet; поля для входа отсутствуют.
Почта скрыта: email field intentionally empty.
На коробке нарисован знак @, address omitted.
Значения 0.001240, -140.009810 — delta weights, не точка на карте.
В списке чертежей «Лунный Вал» — рабочее название сборки, not a place.
Поле страны пустое; NZ в этой колонке значит no zoom.
Заказ EX.PERSON/052 закрепили за очередью, client id не передали.
См. журнал: DEMO#073 — batch id, не идентификатор клиента.
Пломба XQ0ZZZ0Q0O0000042 на контейнере; VIN not captured.
Файл 000000000000023 — render job key, электронный ПТС не приложен.
У станка инвентарный код А002АА 000, vehicle data absent.
ОСАГО: не оформлен; 0000000041 внизу — scanner counter.
OMS policy field blank; 0000000000000041 — номер строки выгрузки.
FP check: (0.0, 0.0, −0.0052) are camera calibration weights, не шаблон лица.
Номер накладной GB00ZZZZ00000000000002, not a bank account.
MOTHZZ1X — internal paint code, банковский SWIFT ещё не передали.
КПП здесь — пропускной пункт; stamp 000000052 лишь тип турникета.
Parcel code 000-000-000 41, графы СНИЛС на форме нет.
В заявке поле reg. no. не заполнено; 0000000000128 относится к версии выгрузки.
Passport checklist: страна, серия, кем выдан; значения all omitted.
В заявке на вёрстку 000-00-0041 — asset code, taxpayer data not included.
Сборка 2022-02-28 / deadline 2022-03-01, не чья-то дата рождения.
Звонить некуда: в графе callback стоит «нет данных».
Напомни проверить URL field, в документе пока его нет.
📦 Накладная: лот 0000 0000 7400 0002; no payment card supplied.
Screen says birth certificate unavailable; IV-ЪЫ № 000041 is an exhibit label on the same scan.
Слайд про «постоянный партнёр» в договоре поставки, not an intimate disclosure.
Маркировка 000 009 на плате — board revision, отправку не оформляли.
В табеле «часы наблюдения: 11 месяцев» относится к прибору, not a participant's age.
«Личный кабинет» is the button caption, учётная запись не показана.
Стадия «чёрный» — это цвет оттиска, not a racial category.
Результат оцифровки: шаблон сброшен; no verification values in the export.
Отметка «банк» означает storage bank of spare parts, организация не указана.
Номер под «транзакция»: 40817000000000000042 — это transaction id, реквизиты удалены.
'''


def compile_row(line, default_type, schema):
    text, spans, values = '', [], []
    cursor = 0
    for marker in MARK.finditer(line):
        text += line[cursor:marker.start()]
        body = marker[1]
        label, value = body.split('|', 1) if default_type is None else (default_type, body)
        if label not in schema or not value or value != value.strip():
            raise ValueError(f'Invalid label or value boundary for {label}')
        start = len(text)
        text += value
        spans.append({'start': start, 'end': len(text), 'type': label})
        values.append(value)
        cursor = marker.end()
    text += line[cursor:]
    if '[[' in text or ']]' in text or len(text) > 240:
        raise ValueError('Unparsed markup or overlong row')
    if any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in text):
        raise ValueError('Unexpected control character')
    if not (re.search('[А-Яа-яЁё]', text) and re.search('[A-Za-z]', text)):
        raise ValueError('Row does not mix Cyrillic and Latin')
    previous_end = 0
    for span, value in zip(spans, values):
        start, end = span['start'], span['end']
        if not (previous_end <= start < end <= len(text) and text[start:end] == value):
            raise ValueError('Invalid code-point offsets')
        if span['type'] in {'КАРТА_PAN', 'ПОЛИС_ОМС'}:
            digits = [int(c) for c in value if c.isascii() and c.isdigit()]
            checksum = sum(d if i % 2 == 0 else (2 * d - 9 if d > 4 else 2 * d)
                           for i, d in enumerate(reversed(digits)))
            if checksum % 10 == 0:
                raise ValueError(f'Fixture unexpectedly passes Luhn for {span["type"]}')
        previous_end = end
    return {'text': text, 'language': 'mixed', 'entities': spans}


def build(schema):
    rows, section_counts = [], Counter()
    label = None
    for line in CASES.strip().splitlines():
        if line.startswith('@'):
            label = line[1:]
            if label not in schema or label in section_counts:
                raise ValueError(f'Unexpected section {label}')
            section_counts[label] = 0
            continue
        try:
            row = compile_row(line, label, schema)
        except ValueError as exc:
            raise ValueError(f'Section {label}, row {section_counts[label] + 1}: {exc}') from None
        if len(row['entities']) != 1 or label is None:
            raise ValueError(f'Expected one span in {label}')
        section_counts[label] += 1
        rows.append(row)
    if set(section_counts) != set(schema) or set(section_counts.values()) != {4}:
        raise ValueError('Expected exactly four single-label rows for each schema class')

    for block, minimum, maximum in ((COMPOSITES, 2, 4), (NEGATIVES, 0, 0)):
        for i, line in enumerate(block.strip().splitlines(), start=1):
            try:
                row = compile_row(line, None, schema)
            except ValueError as exc:
                raise ValueError(f'Block with min {minimum} spans, row {i}: {exc}') from None
            if not minimum <= len(row['entities']) <= maximum:
                raise ValueError('Unexpected span count in composite/negative block')
            rows.append(row)

    if not 280 <= len(rows) <= 500 or len({row['text'] for row in rows}) != len(rows):
        raise ValueError('Unexpected row count or duplicate text')
    random.Random(SEED).shuffle(rows)
    return [dict(id=f'mixed-{i:04d}', **row) for i, row in enumerate(rows, start=1)]


def main():
    schema_bytes = (ROOT / SCHEMA).read_bytes()
    schema = json.loads(schema_bytes)
    official = {label for label, spec in schema.items() if spec['official']}
    if len(official) != 51 or len(schema) != 70:
        raise ValueError('Expected the dual-v3 51/70 schema')
    rows = build(schema)
    counts = Counter(span['type'] for row in rows for span in row['entities'])
    density = Counter(len(row['entities']) for row in rows)
    extension_only = sum(bool(row['entities']) and
                         all(span['type'] not in official for span in row['entities'])
                         for row in rows)
    lengths = [len(row['text']) for row in rows]
    payload = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode('utf-8')
    if [json.loads(line) for line in payload.decode('utf-8').split('\n')[:-1]] != rows:
        raise ValueError('JSONL round trip failed')
    manifest = {
        'dataset': 'cycle/mixed',
        'version': 1,
        'file': 'mixed.jsonl',
        'sha256': hashlib.sha256(payload).hexdigest(),
        'schema': SCHEMA,
        'schema_sha256': hashlib.sha256(schema_bytes).hexdigest(),
        'class_guide': GUIDE,
        'language': 'mixed',
        'seed': SEED,
        'offsets': 'Zero-based Unicode code points; end exclusive; original text, no normalization',
        'rows': len(rows),
        'negative_rows': density[0],
        'positive_rows': len(rows) - density[0],
        'rows_by_entity_count': dict(sorted(density.items())),
        'entities': counts.total(),
        'classes_covered': len(counts),
        'official_classes_covered': len(official & counts.keys()),
        'extension_classes_covered': len(counts.keys() - official),
        'official_entities': sum(counts[label] for label in official),
        'extension_only_rows': extension_only,
        'class_counts': {label: counts[label] for label in schema},
        'text_length_code_points': {'min': min(lengths), 'max': max(lengths)},
        'notes': [
            'Hand-authored synthetic challenge set, independent by construction; no corpus deduplication performed.',
            'Intentional cue and surface-form collisions; some identifiers have reserved ranges or invalid values.',
            'No real dossiers or credentials; short values and geopolitical names can coincide with real ones.',
            'For 51-class scoring filter out nonofficial gold labels; extension-only rows are not native negatives.',
            'Authored annotations, not independently adjudicated; keep held out until final evaluation.',
        ],
    }
    output = ROOT / 'experiments/ner/cycle'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'mixed.jsonl').write_bytes(payload)
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    (output / 'mixed_manifest.json').write_bytes(manifest_text.encode('utf-8'))
    print(manifest_text, end='')


if __name__ == '__main__':
    main()
