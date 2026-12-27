\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{ctujs_phan_a}[2026/12/25 CTU Journal of Science - Part A (XeLaTeX template)]

% Base class: 10pt two-column article
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\LoadClass[10pt]{article}

% ============================================================
% Fonts & encoding (XeLaTeX)
% ============================================================
\RequirePackage{fontspec}
\setmainfont{Times New Roman}
\setsansfont{Arial}
\setmonofont[Scale=0.86]{Consolas}

% ============================================================
% Page geometry — exact match to CTUJS Part A DOCX template
% Paper: 19.0 cm x 27.0 cm (10773 x 15309 twips)
% Margins: top/bottom 2.5 cm (1418), left/right 1.8 cm (1021)
% Header/Footer: 1.5 cm from edge (851)
% Column separation: 0.8 cm (454 twips)
% Printable width: 15.4 cm
% ============================================================
\RequirePackage[
  paperwidth=19.0cm,
  paperheight=27.0cm,
  top=2.5cm,
  bottom=2.5cm,
  left=1.8cm,
  right=1.8cm,
  headheight=14pt,
  headsep=0.55cm,
  footskip=0.95cm,
  columnsep=0.8cm
]{geometry}

% ============================================================
% Core packages
% ============================================================
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{tabularx}
\RequirePackage{array}
\RequirePackage{ragged2e}
\RequirePackage{amsmath,amssymb}
\RequirePackage{xcolor}
\RequirePackage{caption}
\RequirePackage{subcaption}
\RequirePackage{multirow}
\RequirePackage{makecell}
\RequirePackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit,calc}
\RequirePackage{multicol}
\raggedcolumns
\setlength{\columnsep}{0.8cm}
\setlength{\multicolsep}{5pt plus 2pt minus 1pt}
\RequirePackage{fancyhdr}
\RequirePackage{titlesec}
\RequirePackage{enumitem}
\RequirePackage{url}
\def\UrlBreaks{\do\/\do-\do_\do.\do=\do?\do&\do:\do0\do1\do2\do3\do4\do5\do6\do7\do8\do9\do a\do b\do c\do d\do e\do f\do g\do h\do i\do j\do k\do l\do m\do n\do o\do p\do q\do r\do s\do t\do u\do v\do w\do x\do y\do z\do A\do B\do C\do D\do E\do F\do G\do H\do I\do J\do K\do L\do M\do N\do O\do P\do Q\do R\do S\do T\do U\do V\do W\do X\do Y\do Z}
\RequirePackage[authoryear,round]{natbib}
\setcitestyle{aysep={,},yysep={,},citesep={;}}
\RequirePackage[
  colorlinks=true,
  linkcolor=black,
  citecolor=black,
  urlcolor=blue!70!black
]{hyperref}
\newcommand{\figref}[1]{\hyperref[#1]{Hình~\ref*{#1}}}
\newcommand{\tabref}[1]{\hyperref[#1]{Bảng~\ref*{#1}}}

% ============================================================
% Colors
% ============================================================
\definecolor{ctublue}{HTML}{0B4F8A}
\definecolor{ctuamber}{HTML}{F59E0B}

% ============================================================
% Paragraphs & spacing (single-spaced Times New Roman 10pt)
% ============================================================
\setlength{\parindent}{0.5cm}
\setlength{\parskip}{3pt}
\renewcommand{\baselinestretch}{1.0}
\emergencystretch=2.5em
\raggedbottom
\sloppy

% ============================================================
% Table & figure rules and captions (matching DOCX TableTitle/FigureTitlte)
% - Table caption: ABOVE, left-aligned, hanging, 10pt bold, NO trailing period
% - Figure caption: BELOW, centered, 10pt bold, NO trailing period
% - Horizontal borders: 1pt top/header/bottom (Word sz=8), no vertical borders
% ============================================================
\setlength{\heavyrulewidth}{1pt}
\setlength{\lightrulewidth}{1pt}
\setlength{\cmidrulewidth}{0.6pt}

\captionsetup{
  font={normalsize,bf},
  labelfont=bf,
  textfont=bf,
  labelsep=period,
  skip=4pt
}
\captionsetup[table]{
  format=hang,
  justification=raggedright,
  singlelinecheck=false,
  position=above
}
\captionsetup[figure]{
  justification=centering,
  singlelinecheck=true,
  position=below
}
\captionsetup[sub]{
  font={small,normalfont},
  labelfont=normalfont,
  textfont=normalfont,
  labelsep=space
}

\renewcommand{\figurename}{Hình}
\renewcommand{\tablename}{Bảng}
\renewcommand{\refname}{TÀI LIỆU THAM KHẢO}

% Note & source macros beneath tables/figures (9pt italic per DOCX Note style)
\newcommand{\ctunote}[1]{%
  \par\vspace{2.5pt}%
  {\raggedright\fontsize{9}{11}\selectfont\textit{Ghi chú: #1}\par}%
}
\newcommand{\ctusource}[1]{%
  \par\vspace{2pt}%
  {\centering\fontsize{9}{11}\selectfont\textit{(#1)}\par}%
}

% ============================================================
% Four-level heading hierarchy (matching Table 1 of DOCX template)
% Level 1: 10pt bold ALL CAPS "1. GIỚI THIỆU"
% Level 2: 10pt bold sentence case "2.1. ..."
% Level 3: 10pt italic sentence case "3.1.1. ..."
% Level 4: 10pt italic, unnumbered, standalone line
% ============================================================
\titleformat{\section}
  {\normalfont\fontsize{10}{12}\selectfont\bfseries}
  {\thesection.}{0.5em}{\MakeUppercase}
\titlespacing*{\section}{0pt}{9pt}{3pt}

\titleformat{\subsection}
  {\normalfont\fontsize{10}{12}\selectfont\bfseries}
  {\thesubsection.}{0.45em}{}
\titlespacing*{\subsection}{0pt}{7pt}{2.5pt}

\titleformat{\subsubsection}
  {\normalfont\fontsize{10}{12}\selectfont\itshape}
  {\thesubsubsection.}{0.45em}{}
\titlespacing*{\subsubsection}{0pt}{5pt}{2pt}

\newcommand{\ctusubsubsubsection}[1]{%
  \par\vspace{4pt}%
  \noindent{\normalfont\fontsize{10}{12}\selectfont\itshape #1}\par\vspace{1.5pt}%
}

% ============================================================
% Header & footer (matching header1.xml / footer1.xml)
% Left header: 8.5pt italic "Tạp chí Khoa học Đại học Cần Thơ"
% Right header: 8.5pt italic issue metadata
% No horizontal rules on header/footer
% Footer center: 10pt upright page number
% ============================================================
\newcommand{\@ctuissue}{Tập \dots, Số \dots A (202\dots): trang--trang}
\newcommand{\ctuissue}[1]{\renewcommand{\@ctuissue}{#1}}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\fontsize{8.5}{10.5}\selectfont\textit{Tạp chí Khoa học Đại học Cần Thơ}}
\fancyhead[R]{\fontsize{8.5}{10.5}\selectfont\textit{\@ctuissue}}
\fancyfoot[C]{\fontsize{10}{12}\selectfont\thepage}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}

% ============================================================
% Front-matter metadata commands
% ============================================================
\newcommand{\@ctubanner}{assets/ctujs_phan_a_banner.png}
\newcommand{\ctubanner}[1]{\renewcommand{\@ctubanner}{#1}}

\newcommand{\@ctudoi}{10.22144/ctujos.20xx.xxx}
\newcommand{\ctudoi}[1]{\renewcommand{\@ctudoi}{#1}}

\newcommand{\@ctutitlevi}{}
\newcommand{\ctutitlevi}[1]{\renewcommand{\@ctutitlevi}{#1}}

\newcommand{\@ctutitleen}{}
\newcommand{\ctutitleen}[1]{\renewcommand{\@ctutitleen}{#1}}

\newcommand{\@ctuauthorsvi}{}
\newcommand{\ctuauthorsvi}[1]{\renewcommand{\@ctuauthorsvi}{#1}}

\newcommand{\@ctuauthorsen}{}
\newcommand{\ctuauthorsen}[1]{\renewcommand{\@ctuauthorsen}{#1}}

\newcommand{\@ctuaffilvi}{}
\newcommand{\ctuaffilvi}[1]{\renewcommand{\@ctuaffilvi}{#1}}

\newcommand{\@ctuaffilen}{}
\newcommand{\ctuaffilen}[1]{\renewcommand{\@ctuaffilen}{#1}}

\newcommand{\@ctucorresponding}{}
\newcommand{\ctucorresponding}[1]{\renewcommand{\@ctucorresponding}{#1}}

\newcommand{\@ctureceived}{dd/mm/yyyy}
\newcommand{\ctureceived}[1]{\renewcommand{\@ctureceived}{#1}}

\newcommand{\@cturevised}{dd/mm/yyyy}
\newcommand{\cturevised}[1]{\renewcommand{\@cturevised}{#1}}

\newcommand{\@ctuaccepted}{dd/mm/yyyy}
\newcommand{\ctuaccepted}[1]{\renewcommand{\@ctuaccepted}{#1}}

\newcommand{\@ctuabstractvi}{}
\newcommand{\ctuabstractvi}[1]{\renewcommand{\@ctuabstractvi}{#1}}

\newcommand{\@ctukeywordsvi}{}
\newcommand{\ctukeywordsvi}[1]{\renewcommand{\@ctukeywordsvi}{#1}}

\newcommand{\@ctuabstracten}{}
\newcommand{\ctuabstracten}[1]{\renewcommand{\@ctuabstracten}{#1}}

\newcommand{\@ctukeywordsen}{}
\newcommand{\ctukeywordsen}[1]{\renewcommand{\@ctukeywordsen}{#1}}

% ============================================================
% Page 1 front matter (1-column banner + asymmetric 2-column block)
% Left column: 5.50 cm | Gap: 0.50 cm | Right column: 9.40 cm (= 15.40 cm)
% ============================================================
\newcommand{\makectufrontmatter}{%
  \onecolumn
  \thispagestyle{fancy}%
  \begingroup
    \setlength{\parindent}{0pt}%
    \setlength{\parskip}{0pt}%
    % Official CTUJS Part A banner (15.40 cm x 2.44 cm)
    \noindent\includegraphics[width=\textwidth]{\@ctubanner}\par
    \vspace{3pt}%
    % DOI right-aligned (9.5pt italic)
    \hfill{\fontsize{9.5}{11.5}\selectfont\textit{DOI:\@ctudoi}}\par
    \vspace{4pt}%
    % Vietnamese title (12pt bold ALL CAPS)
    {\raggedright\fontsize{12}{14}\selectfont\bfseries\MakeUppercase{\@ctutitlevi}\par}%
    \vspace{4pt}%
    % Authors (10pt upright)
    {\raggedright\fontsize{10}{12}\selectfont\@ctuauthorsvi\par}%
    \vspace{2pt}%
    % Affiliations & corresponding author (9.5pt italic)
    {\raggedright\fontsize{9.5}{11.5}\selectfont\textit{\@ctuaffilvi}\par}%
    {\raggedright\fontsize{9.5}{11.5}\selectfont\textit{$^{*}$Tác giả liên hệ (Corresponding author): \@ctucorresponding}\par}%
    \vspace{4pt}%
    \noindent\rule{\textwidth}{1.0pt}\par
    \vspace{5pt}%
    % Asymmetric 2-column block matching DOCX TBL[7]
    \noindent
    \begin{minipage}[t]{5.10cm}
      \setlength{\parindent}{0pt}%
      \raggedright
      {\fontsize{9}{11.0}\selectfont
      \textbf{\textit{Thông tin chung (Article Information)}}\par\vspace{5pt}%
      \textit{Nhận bài (Received): \@ctureceived}\\
      \textit{Sửa bài (Revised): \@cturevised}\\
      \textit{Duyệt đăng (Accepted): \@ctuaccepted}\par\vspace{8pt}%
      \textbf{\textit{Title:}} \textit{\@ctutitleen}\par\vspace{8pt}%
      \textbf{\textit{Author(s):}} \textit{\@ctuauthorsen}\par\vspace{8pt}%
      \textbf{\textit{Affiliation(s):}} \textit{\@ctuaffilen}\par}%
    \end{minipage}%
    \hspace{0.45cm}%
    \begin{minipage}[t]{9.85cm}
      \setlength{\parindent}{0pt}%
      {\fontsize{9.2}{11.0}\selectfont
      \textbf{TÓM TẮT}\par\vspace{2pt}%
      \justifying
      \textit{\@ctuabstractvi}\par\vspace{3pt}%
      \raggedright
      {\fontsize{9}{10.8}\selectfont\textbf{\textit{Từ khóa:}} \textit{\@ctukeywordsvi}\par}%
      \vspace{8pt}%
      \textbf{ABSTRACT}\par\vspace{2pt}%
      \justifying
      \textit{\@ctuabstracten}\par\vspace{3pt}%
      \raggedright
      {\fontsize{9}{10.8}\selectfont\textbf{\textit{Keywords:}} \textit{\@ctukeywordsen}\par}}%
    \end{minipage}\par
    \vspace{6pt}%
    \noindent\rule{\textwidth}{1.0pt}\par
  \endgroup
  \clearpage
  \setlength{\parindent}{0.5cm}%
  \setlength{\parskip}{3pt}%
  \fontsize{10}{12}\selectfont
}

% ============================================================
% Unnumbered Acknowledgments & CTUJS APA 7 Bibliography helpers
% ============================================================
\newcommand{\ctuacknowledgments}[1]{%
  \section*{LỜI CẢM TẠ}%
  #1\par
}

\newcommand{\ctubibliography}[1]{%
  \begingroup
    \renewcommand{\refname}{TÀI LIỆU THAM KHẢO}%
    \fontsize{8.7}{10.4}\selectfont
    \setlength{\bibsep}{1.8pt}%
    \setlength{\bibhang}{0.5cm}%
    \raggedright
    \interlinepenalty=10000
    \bibliographystyle{ctujs_apa7}%
    \bibliography{#1}%
  \endgroup
}
