; InterviewCopilot - Inno Setup 6 installer script.
;
; Build (from the project root, after PyInstaller has produced dist\InterviewCopilot):
;     "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer\installer.iss
;
; Output: dist\InterviewCopilot_Setup.exe
;
; User data (resumes, job descriptions, database, logs) lives in
; %APPDATA%\InterviewCopilot and is deliberately NOT touched by install,
; upgrade or uninstall - reinstalling never loses your data.

#define MyAppName "InterviewCopilot"
#define MyAppVersion "1.2.0"
#define MyAppPublisher "InterviewCopilot"
#define MyAppExeName "InterviewCopilot.exe"
#define MySourceDir "..\dist\InterviewCopilot"

[Setup]
AppId={{B4C1E0A2-7E3D-4B7A-9C2E-5F0C8D6A1E11}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=InterviewCopilot_Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}
SetupLogging=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
