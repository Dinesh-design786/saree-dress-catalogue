using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;

public sealed class Catalogue
{
    const int Width = 1080, Height = 1440;
    const double Tau = 2 * Math.PI;
    const double Scale = 1.38;
    readonly double sine, cosine;
    readonly int[] pixels = new int[Width * Height];
    readonly bool[] protectedFabric = new bool[Width * Height];
    bool drawingFabric;
    readonly float[] depth = new float[Width * Height];

    struct V
    {
        public double X, Y, Z;
        public V(double x, double y, double z) { X = x; Y = y; Z = z; }
        public static V operator -(V a, V b) { return new V(a.X-b.X,a.Y-b.Y,a.Z-b.Z); }
    }

    sealed class Texture
    {
        readonly int[] data;
        readonly int width, height;
        public Texture(string dir, string name)
        {
            using (var source = new Bitmap(Path.Combine(dir, name + ".jpg")))
            using (var bitmap = new Bitmap(source.Width, source.Height, PixelFormat.Format32bppArgb))
            {
                width = bitmap.Width;
                height = bitmap.Height;
                using (var g = Graphics.FromImage(bitmap)) g.DrawImageUnscaled(source, 0, 0);
                data = new int[width * height];
                Transfer(bitmap, data, false);
            }
        }
        // Coordinates correspond to reference previews with a long edge of 520 px.
        public int At(double x, double y)
        {
            double factor = Math.Max(width, height) / 520.0;
            int ix = Math.Max(0, Math.Min(width - 1, (int)(x * factor)));
            int iy = Math.Max(0, Math.Min(height - 1, (int)(y * factor)));
            return data[iy * width + ix];
        }
    }

    static void Transfer(Bitmap bitmap, int[] data, bool write)
    {
        var bits = bitmap.LockBits(new Rectangle(0, 0, bitmap.Width, bitmap.Height),
            write ? ImageLockMode.WriteOnly : ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        try
        {
            for (int y = 0; y < bitmap.Height; y++)
            {
                var ptr = IntPtr.Add(bits.Scan0, y * bits.Stride);
                if (write) Marshal.Copy(data, y * bitmap.Width, ptr, bitmap.Width);
                else Marshal.Copy(ptr, data, y * bitmap.Width, bitmap.Width);
            }
        }
        finally { bitmap.UnlockBits(bits); }
    }

    static int Rgb(int r, int g, int b) { return (255 << 24) | (r << 16) | (g << 8) | b; }
    static int Grade(int color, double light)
    {
        return Rgb(Channel(color, 16, light), Channel(color, 8, light), Channel(color, 0, light));
    }
    static int Channel(int color, int shift, double light)
    {
        return Math.Max(0, Math.Min(255, (int)(((color >> shift) & 255) * light + 0.5)));
    }

    Catalogue(double yaw)
    {
        sine = Math.Sin(yaw);
        cosine = Math.Cos(yaw);
        for (int y = 0; y < Height; y++)
        for (int x = 0; x < Width; x++)
        {
            double glow = Math.Exp(-Math.Pow((x-408)/670.0,2)-Math.Pow((y-490)/940.0,2));
            double shadow = Math.Exp(-Math.Pow((x-571)/226.0,2)-Math.Pow((y-1283)/27.0,2));
            int tone = (int)(12*glow-28*shadow);
            int grain = ((x*137+y*71+x*y*17)&7)/3-1;
            pixels[y*Width+x] = Rgb(226+tone+grain,218+tone+grain,206+tone+grain);
            depth[y*Width+x] = float.PositiveInfinity;
        }
    }

    V Project(V p)
    {
        double x = p.X*cosine - p.Z*sine;
        double z = p.X*sine + p.Z*cosine;
        return new V(Width/2.0 + Scale*(x+7), 1279 + Scale*(p.Y + .063*z), z);
    }

    static double Edge(V a, V b, double x, double y)
    {
        return (b.X-a.X)*(y-a.Y)-(b.Y-a.Y)*(x-a.X);
    }

    void Triangle(V a, V b, V c, V ua, V ub, V uc, Func<double,double,int> sample, bool lit)
    {
        V ab = b-a, ac = c-a;
        var normal = new V(ab.Y*ac.Z-ab.Z*ac.Y, ab.Z*ac.X-ab.X*ac.Z, ab.X*ac.Y-ab.Y*ac.X);
        double length = Math.Sqrt(normal.X*normal.X+normal.Y*normal.Y+normal.Z*normal.Z);
        if (length < .00001) return;
        a = Project(a); b = Project(b); c = Project(c);
        double area = Edge(a,b,c.X,c.Y);
        if (Math.Abs(area)<.00001) return;
        double facing = area > 0 ? -1 : 1;
        double light = lit ? .88 + .16 * facing * (-.37*normal.X-.47*normal.Y-.80*normal.Z)/length : 1;
        int left = Math.Max(0,(int)Math.Floor(Math.Min(a.X,Math.Min(b.X,c.X))));
        int right = Math.Min(Width-1,(int)Math.Ceiling(Math.Max(a.X,Math.Max(b.X,c.X))));
        int top = Math.Max(0,(int)Math.Floor(Math.Min(a.Y,Math.Min(b.Y,c.Y))));
        int bottom = Math.Min(Height-1,(int)Math.Ceiling(Math.Max(a.Y,Math.Max(b.Y,c.Y))));
        for (int y=top; y<=bottom; y++)
        for (int x=left; x<=right; x++)
        {
            double pa=Edge(b,c,x+.5,y+.5)/area, pb=Edge(c,a,x+.5,y+.5)/area, pc=1-pa-pb;
            if (Math.Min(pa,Math.Min(pb,pc)) < -1e-7) continue;
            float z=(float)(pa*a.Z+pb*b.Z+pc*c.Z);
            int index=y*Width+x;
            if (z>=depth[index]) continue;
            int color=sample(pa*ua.X+pb*ub.X+pc*uc.X,pa*ua.Y+pb*ub.Y+pc*uc.Y);
            if (color==0) continue;
            pixels[index]=Grade(color,light);
            depth[index]=z;
            protectedFabric[index]=drawingFabric;
        }
    }

    void Surface(int columns, int rows, Func<double,double,V> shape, Func<double,double,int> sample, bool lit=true)
    {
        for (int j=0;j<rows;j++)
        for (int i=0;i<columns;i++)
        {
            double u=(double)i/columns, v=(double)j/rows;
            double nextU=(double)(i+1)/columns, nextV=(double)(j+1)/rows;
            V a=shape(u,v), b=shape(nextU,v), c=shape(nextU,nextV), d=shape(u,nextV);
            V ua=new V(u,v,0), ub=new V(nextU,v,0), uc=new V(nextU,nextV,0), ud=new V(u,nextV,0);
            Triangle(a,b,c,ua,ub,uc,sample,lit);
            Triangle(a,c,d,ua,uc,ud,sample,lit);
        }
    }

    void Oval(double x,double y,double z,double rx,double ry,double rz,int color,double tilt=0)
    {
        double ct=Math.Cos(tilt), st=Math.Sin(tilt);
        Surface(48,30,(u,v)=>{
            double a=Tau*u, b=Math.PI*v;
            double dx=rx*Math.Sin(b)*Math.Sin(a), dy=-ry*Math.Cos(b);
            return new V(x+dx*ct-dy*st,y+dx*st+dy*ct,z-rz*Math.Sin(b)*Math.Cos(a));
        },(u,v)=>color);
    }

    static double Mix(double a,double b,double t) { return a+(b-a)*t; }
    static double Clamp(double x) { return Math.Max(0,Math.Min(1,x)); }
    static double Smooth(double x) { x=Clamp(x);return x*x*(3-2*x); }
    static double Profile(double t, params double[] samples)
    {
        double p=Clamp(t)*(samples.Length-1);
        int i=Math.Min(samples.Length-2,(int)p);
        return Mix(samples[i],samples[i+1],Smooth(p-i));
    }

    void Arm(V a,V b,double rx,double rz,int color)
    {
        V d=b-a;
        Oval((a.X+b.X)/2,(a.Y+b.Y)/2,(a.Z+b.Z)/2,rx,
            Math.Sqrt(d.X*d.X+d.Y*d.Y)/2+rx*.66,rz,color,-Math.Atan2(d.X,d.Y));
    }

    void Figure()
    {
        int skin=Rgb(184,121,86), hair=Rgb(37,26,24), blue=Rgb(16,86,120);
        Oval(0,-715,0,28,43,26,skin);
        Oval(0,-669,0,92,46,44,skin);
        Surface(80,48,(u,v)=>{
            double a=Tau*u;
            double w=Profile(v,86,79,65,57,69,85);
            double d=Profile(v,40,46,41,34,42,50);
            return new V(w*Math.Sin(a),-681+234*v,-d*Math.Cos(a));
        },(u,v)=>v<.24*Math.Sqrt(Math.Max(0,1-Math.Pow(Math.Sin(Tau*u)/.81,2))) ? skin : blue);
        Arm(new V(-83,-662,0),new V(-111,-529,-2),24,23,skin);
        Arm(new V(-111,-548,-2),new V(-120,-426,-19),18,18,skin);
        Arm(new V(83,-658,6),new V(112,-545,9),24,23,skin);
        Arm(new V(112,-565,9),new V(116,-437,0),17,18,skin);
        Arm(new V(-80,-664,0),new V(-91,-610,-1),25,25,blue);
        Arm(new V(80,-664,4),new V(92,-608,7),26,25,blue);
        Hand(-120,-423,-20,skin,-.10);
        Hand(116,-433,0,skin,.08);

        Oval(0,-778,22,45,62,35,hair);
        Oval(4,-748,42,28,31,25,hair);
        Oval(-40,-780,-2,8,14,9,skin);
        Oval(40,-780,-2,8,14,9,skin);
        Oval(-43,-770,-6,3.8,5,3.4,Rgb(216,173,91));
        Oval(43,-770,-6,3.8,5,3.4,Rgb(216,173,91));
        Surface(112,90,(u,v)=>{
            double a=Tau*u, b=Math.PI*v;
            double jaw=1-.25*Smooth((v-.57)/.35);
            double face=Math.Max(0,Math.Cos(a));
            double eyeY=Math.Exp(-Math.Pow((v-.48)/.075,2));
            double cheek=Math.Exp(-Math.Pow((v-.60)/.17,2))*Math.Abs(Math.Sin(a));
            return new V(44*Math.Sin(b)*Math.Sin(a)*jaw,-792-58*Math.Cos(b),
                -39*Math.Sin(b)*Math.Cos(a)+face*(4*eyeY-6*cheek));
        },(u,v)=>{
            double rose=Math.Exp(-Math.Pow((v-.57)/.11,2)) * Math.Pow(Math.Abs(Math.Sin(Tau*u)),2);
            int grain=(int)(2*Math.Sin(910*u+336*v)*Math.Sin(573*v-225*u));
            return Rgb(188+(int)(12*rose)+grain,128-(int)(5*rose)+grain,94+grain);
        });
        Surface(104,46,(u,v)=>{
            double a=Tau*u;
            double b=v*(1.06+.94*Smooth((.90-Math.Cos(a))/.9)+.11*Math.Sin(a));
            return new V(46*Math.Sin(b)*Math.Sin(a),-793-60*Math.Cos(b),-41*Math.Sin(b)*Math.Cos(a));
        },(u,v)=>{
            double strand=.9+.1*Math.Sin(574*u+11*v)+.07*Math.Sin(216*u-9*v);
            return Grade(hair,strand);
        });
        for(int sign=-1;sign<=1;sign+=2)
        {
            int x=sign*17;
            Oval(x,-804,-33,10,1.7,2.5,hair,sign*.15);
            Oval(x,-796,-34,9,3.1,3.2,Rgb(91,53,43),sign*.10);
            Oval(x,-796,-36,7.4,2.4,2.4,Rgb(220,196,174),sign*.10);
            Oval(x-sign,-796,-38,2.65,2.45,1.4,Rgb(50,32,27));
            Oval(x-sign-.7,-797,-39.1,.65,.65,.5,Rgb(245,226,198));
        }
        Oval(0,-786,-38,5.6,12,8.5,skin);
        Oval(0,-778,-42,6.4,4.8,5.8,Rgb(192,126,90));
        Oval(-4.1,-776,-43,2.1,1.05,1.1,Rgb(113,65,49));
        Oval(4.1,-776,-43,2.1,1.05,1.1,Rgb(113,65,49));
        Oval(0,-762,-37,10.8,2.5,2.4,Rgb(133,64,55));
        Oval(0,-760.2,-36.9,8.4,2.4,2.1,Rgb(173,89,77));
        Oval(0,-762.5,-39.2,8.3,.65,.8,Rgb(97,47,42));
    }

    void Hand(double x,double y,double z,int skin,double tilt)
    {
        Oval(x,y,z,11,20,7,skin,tilt);
        for(int i=0;i<4;i++)
            Oval(x-6+i*4.1,y+19+Math.Sin(i*.8)*4,z-1,2.8,11,3,skin,tilt+.04*i);
        Oval(x+(x<0?9:-9),y+4,z-2,3.5,10,4,skin,x<0?-.39:.39);
    }

    void Saree(Texture flat, Texture pallu, Texture body, Texture border)
    {
        Figure();
        drawingFabric=true;
        Surface(160,105,(u,v)=>{
            double a=u*Tau;
            double pleat=(Math.Sin(a*18)+.36*Math.Sin(a*34))*Mix(1.8,7.4,v);
            double rx=Profile(v,58,78,86,91,105,128);
            double rz=Profile(v,37,49,49,51,57,72);
            return new V((rx+pleat)*Math.Sin(a)-13*v,-521+519*v-3*Math.Cos(a*9)*v,
                -(rz+pleat)*Math.Cos(a));
        },(u,v)=>{
            if(v>.974) return border.At(9+(u*2900)%500,340+(v-.974)/.026*28);
            if(v>.83) return flat.At(21+(u*830)%292,259+(v-.83)/.144*39);
            return body.At(4+(u*1300)%512,3+(v*1090)%392);
        });

        // Body crosses the chest and feeds into the shoulder panel.
        Surface(84,58,(u,v)=>{
            double x=Mix(-76,76,u);
            double top=Mix(-495,-687,u)-13*Math.Sin(Math.PI*u);
            return new V(x,top+v*Mix(118,101,u),-53-13*Math.Sin(Math.PI*u)-3*Math.Sin(v*25+u*7));
        },(u,v)=>{
            if(v<.065) return border.At(7+(u*920)%505,340+v/.065*27);
            if(v<.27) return flat.At(20+u*286,298-(v-.065)/.205*38);
            return body.At(4+u*510,3+v*388);
        });

        // The entire pallu is mapped once, left to right and shoulder to hem.
        Surface(92,116,(u,v)=>{
            double spread=Profile(v,47,76,112,143,177,211);
            double center=Profile(v,69,90,102,111,125,145);
            double z=Profile(v,-40,-69,-79,-87,-91,-88);
            double fold=(4+5*v)*Math.Sin(Tau*(2.05*u+.14*v))+3*Math.Sin(Tau*(4.1*u-.17*v));
            double x=center+(u-.5)*spread;
            double y=-682+680*v+Mix(16,0,v)*Math.Pow(2*u-1,2)+3*Math.Sin(Tau*u)*v;
            return new V(x,y,z+fold+24*(u-.5));
        },(u,v)=>{
            if(v<.53)
                return body.At(3+u*513,4+(v*1750)%390);
            double t=(v-.53)/.47;
            double left=Mix(9,11,t), right=Mix(509,508,t);
            return pallu.At(Mix(left,right,u),1+t*351);
        });
    }

    static PointF[] Points(params float[] xy)
    {
        var pts=new PointF[xy.Length/2];
        for(int i=0;i<pts.Length;i++) pts[i]=new PointF(xy[i*2],xy[i*2+1]);
        return pts;
    }

    static void Cut(Graphics g, Bitmap source, PointF[] outline, Matrix transform)
    {
        var state=g.Save();
        try
        {
            g.Transform=transform;
            using (var path=new GraphicsPath())
            {
                path.AddPolygon(outline);
                g.SetClip(path);
                float scale=520f/Math.Max(source.Width,source.Height);
                g.DrawImage(source,new RectangleF(0,0,source.Width*scale,source.Height*scale));
            }
        }
        finally { g.Restore(state); }
    }

    static void Sleeve(Graphics g, Bitmap close, bool left)
    {
        PointF[] polygon=left ?
            Points(8,109,70,81,114,64,148,48,176,48,178,81,164,116,137,116,116,122,80,141,41,167,29,156) :
            Points(306,45,336,49,377,56,418,66,458,75,491,85,484,109,470,150,450,143,410,130,375,121,329,113,315,102);
        using(var transform=new Matrix())
        {
            transform.Translate(542,272);
            transform.Scale(1.82f,1.82f);
            transform.Translate(-243,-31);
            transform.RotateAt(left?-30:32,new PointF(left?157:322,left?67:64));
            Cut(g,close,polygon,transform);
        }
    }

    void Dress(string dir, string output, string masks)
    {
        Oval(0,-355,35,8,350,8,Rgb(101,82,61));
        Oval(0,-8,36,122,9,52,Rgb(102,83,64));
        Oval(0,-644,10,111,80,35,Rgb(153,130,100));
        Oval(0,-708,5,41,48,34,Rgb(178,153,116));
        Oval(0,-749,5,35,9,32,Rgb(110,89,66));
        using(var flat=new Bitmap(Path.Combine(dir,"dress-flat.jpg")))
        using(var close=new Bitmap(Path.Combine(dir,"dress-close.jpg")))
        using(var bitmap=ToBitmap())
        using(var fabric=new Bitmap(Width,Height,PixelFormat.Format32bppArgb))
        using(var g=Graphics.FromImage(fabric))
        {
            g.SmoothingMode=SmoothingMode.AntiAlias;
            g.InterpolationMode=InterpolationMode.HighQualityBicubic;
            g.PixelOffsetMode=PixelOffsetMode.HighQuality;
            using(var trousers=new Matrix(1.82f,0,0,2.12f,139,130))
            {
                Cut(g,flat,Points(153,258,140,320,151,326,174,334,211,335,251,333,284,325,303,315,300,296,281,271,274,251,293,266,311,286,329,315,358,354,384,390,396,415,400,436,375,444,325,463,273,474,246,483,230,481,217,467,209,446,207,471,175,473,150,469,124,459,96,452,72,442,29,420,42,395,59,366,82,335,104,309,127,283,141,262),trousers);
            }
            Sleeve(g,close,true);
            Sleeve(g,close,false);
            using(var kurta=new Matrix(1.82f,0,0,1.82f,542-243*1.82f,272-31*1.82f))
            {
                Cut(g,close,Points(154,48,175,40,198,32,208,31,216,42,225,53,239,62,256,65,269,62,277,52,284,35,291,30,312,39,321,49,325,74,328,105,323,131,315,152,311,178,311,201,312,224,312,248,317,273,323,297,328,317,317,322,287,332,248,340,203,338,178,333,154,322,157,306,163,282,169,251,173,218,176,188,178,157,174,137,163,120,159,100,157,73),kurta);
            }
            using(var dupatta=new Matrix(1.48f,.30f,-.12f,2.13f,82,-167))
            {
                // Keep the complete metallic trim and taper from the original dupatta.
                Cut(g,flat,Points(433,151,444,148,455,152,456,170,462,193,465,215,470,244,475,273,481,307,488,337,492,365,496,387,497,393,490,399,475,403,457,403,461,414,445,413,430,409,416,407,398,400,403,386,409,367,414,345,420,315,424,287,426,254,427,222,430,191),dupatta);
            }
            using(var composite=Graphics.FromImage(bitmap)) composite.DrawImageUnscaled(fabric,0,0);
            bitmap.Save(Path.Combine(output,"03-dress-mannequin.png"),ImageFormat.Png);
            if(masks!=null)
            {
                var fabricPixels=new int[Width*Height];
                Transfer(fabric,fabricPixels,false);
                for(int i=0;i<fabricPixels.Length;i++)
                    protectedFabric[i]=(fabricPixels[i]>>24)!=0;
                SaveMask(Path.Combine(masks,"03-dress-mannequin.png"));
            }
        }
    }

    Bitmap ToBitmap()
    {
        var bitmap=new Bitmap(Width,Height,PixelFormat.Format32bppArgb);
        Transfer(bitmap,pixels,true);
        return bitmap;
    }

    void Save(string file)
    {
        using(var bitmap=ToBitmap()) bitmap.Save(file,ImageFormat.Png);
    }

    void SaveMask(string file)
    {
        var mask=new int[Width*Height];
        for(int i=0;i<mask.Length;i++) mask[i]=protectedFabric[i] ? -1 : Rgb(0,0,0);
        using(var bitmap=new Bitmap(Width,Height,PixelFormat.Format32bppArgb))
        {
            Transfer(bitmap,mask,true);
            bitmap.Save(file,ImageFormat.Png);
        }
    }

    public static void Run(string dir,string output,string masks)
    {
        var flat=new Texture(dir,"saree-flat");
        var pallu=new Texture(dir,"saree-pallu-as-it-hangs");
        var body=new Texture(dir,"saree-body-close");
        var border=new Texture(dir,"saree-border-close");
        var front=new Catalogue(0);
        front.Saree(flat,pallu,body,border);
        front.Save(Path.Combine(output,"01-saree-front.png"));
        var angle=new Catalogue(-.88);
        angle.Saree(flat,pallu,body,border);
        angle.Save(Path.Combine(output,"02-saree-side.png"));
        if(masks!=null)
        {
            front.SaveMask(Path.Combine(masks,"01-saree-front.png"));
            angle.SaveMask(Path.Combine(masks,"02-saree-side.png"));
        }
        new Catalogue(0).Dress(dir,output,masks);
    }
}



